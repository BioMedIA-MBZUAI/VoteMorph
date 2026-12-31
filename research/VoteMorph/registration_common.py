import contextlib
import csv
import json
import os
import random
from importlib.metadata import PackageNotFoundError, version
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from configuration_data import LEGACY_MODEL_FIELDS, LossConfig, MODEL_REVISION, ModelConfig
from console_reporting import BatchProgress
from evaluation_metrics import jacobian_numpy
from registration_data import label_table


def model_config_from_args(args):
    return ModelConfig(**{field.name: getattr(args, field.name) for field in fields(ModelConfig)})


def loss_config_from_args(args):
    return LossConfig(**{field.name: getattr(args, field.name) for field in fields(LossConfig)})


def setup_runtime(args, seed):
    if args.workers < 0 or args.threads < 1:
        raise ValueError('workers must be nonnegative and threads must be positive')
    device = torch.device(args.device)
    if device.type not in ('cuda', 'cpu'):
        raise ValueError('Use cpu or a single cuda device, for example cuda:0')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but is unavailable in this PyTorch installation')
        index = device.index if device.index is not None else 0
        if index >= torch.cuda.device_count():
            raise ValueError(f'CUDA device index {index} is unavailable')
        device = torch.device('cuda', index)
        torch.cuda.set_device(index)
    torch.set_num_threads(args.threads)
    os.environ.setdefault('ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS', str(args.threads))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    precision = args.precision
    if precision == 'auto':
        precision = ('bfloat16' if torch.cuda.is_bf16_supported() else 'float16') if device.type == 'cuda' else 'float32'
    if device.type == 'cpu' and precision != 'float32':
        raise ValueError('Use float32 on CPU; CUDA supports the mixed-precision training path')
    if precision == 'bfloat16' and not torch.cuda.is_bf16_supported():
        raise ValueError('This CUDA device does not support BF16; use float16 or float32')
    dtype = {'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16}[precision]
    return device, dtype, precision


def autocast_context(device, dtype):
    if dtype == torch.float32:
        return contextlib.nullcontext()
    return torch.autocast(device.type, dtype=dtype)


def move_batch(batch, device, include_labels=True):
    return {name: value.to(device, non_blocking=device.type == 'cuda') if torch.is_tensor(value) and (include_labels or not name.endswith('_labels')) else value
            for name, value in batch.items()}


def loader_for(dataset, args, shuffle=False, generator=None):
    return DataLoader(dataset, batch_size=1, shuffle=shuffle, num_workers=args.workers,
                      pin_memory=str(args.device).startswith('cuda'), drop_last=False,
                      generator=generator, persistent_workers=False)   # a persistent iterator would draw from the generator differently after a resume


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def model_forward(model, batch, compute_capacity=False, reverse=False):
    fixed, moving = ('moving', 'fixed') if reverse else ('fixed', 'moving')
    return model(batch[fixed], batch[moving], batch['affine'], compute_capacity=compute_capacity,
                 fixed_mask=batch[fixed + '_mask'], moving_mask=batch[moving + '_mask'])


def validate(model, criterion, loader, device, dtype, cell_metrics=False, *,
             epoch=None, epochs=None, progress=True, progress_interval=1.0):
    from evaluation import validation_registration_scores
    model.eval()
    criterion.eval()
    totals = {}
    with torch.inference_mode(), BatchProgress('Validation', len(loader), epoch, epochs,
                                               enabled=progress, interval=progress_interval) as bar:
        for batch in loader:
            index = int(batch['index'].item())
            batch = move_batch(batch, device)
            with autocast_context(device, dtype):
                output = model_forward(model, batch, criterion.config.lam_cap > 0)
                reverse = model_forward(model, batch, False, True) if criterion.config.lam_inverse else None
            losses = criterion(output, batch, reverse)
            values = {'loss_' + name: float(value) for name, value in losses.items()}
            field = output['U_dense'][0].float()  # scored on its device (see validation_registration_scores)
            values.update(validation_registration_scores(loader.dataset, index, field, cell_metrics))
            for name, value in values.items():
                if isinstance(value,(float,int,np.number)):
                    if not np.isfinite(value):
                        raise FloatingPointError(f'Nonfinite validation {name}')
                    totals.setdefault(name, []).append(value)
            dice = float(np.mean(totals['dice'])) if totals.get('dice') else None
            folding = float(np.mean(totals['nonpositive_jacobian'])) if totals.get('nonpositive_jacobian') else None
            bar.update(loss=f'{np.mean(totals["loss_total"]):.6f}',
                       Dice='n/a' if dice is None else f'{dice:.4f}',
                       fold='n/a' if folding is None else f'{100 * folding:.3f}%')
            del output, reverse, losses, batch
    return {name: float(np.mean(values)) for name, values in totals.items()}


def display_epoch(epoch, target, train, validation, lr, seconds, peaks, counts, control, improved,
                  validation_seconds=None):
    from console_reporting import metric_row, print_epoch_report, selection_status_rows, validation_metric_rows
    validated = bool(validation)
    rows = [('Pairs', str(counts[0]), str(counts[1]) if validated else 'not run'),
            metric_row('Total loss', train.get('total'), validation.get('loss_total'))]
    for name in ('sim', 'aux_sim', 'diff', 'bend', 'jac', 'cell_jac', 'cap', 'dice', 'inverse'):
        rows.append(metric_row('Loss ' + name, train.get(name), validation.get('loss_' + name)))
    rows.extend(validation_metric_rows(validation, train.get('metric_dice')))
    print_epoch_report(epoch, target, lr, seconds, validation_seconds, peaks, rows,
                       selection_status_rows(control, validated, improved))


def atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    from result_schema import safe_value
    temporary.write_text(json.dumps(safe_value(payload), indent=2, allow_nan=False))
    os.replace(temporary, path)


def write_history(path, rows):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(path, model, optimizer, scheduler, scaler, config, epoch,
                    best_dice, stale_epochs, history, generator):
    state = np.random.get_state()
    model_device = next(model.parameters()).device
    payload = {
        'checkpoint_type': 'votemorph_full_volume', 'format_version': MODEL_REVISION, 'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict() if scheduler else None,
        'scaler': scaler.state_dict(), 'config': config, 'training_control': config.get('training_control_state'), 'epoch': epoch, 'best_dice': best_dice,
        'stale_epochs': stale_epochs, 'history': history, 'generator_state': generator.get_state(),
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state(model_device) if model_device.type == 'cuda' else None,
        'python_rng': random.getstate(),
        'numpy_rng': [state[0], state[1].tolist(), state[2], state[3], state[4]],
    }
    temporary = Path(path).with_suffix('.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def read_checkpoint(path):
    try:
        payload = torch.load(path, map_location='cpu', weights_only=True)
    except Exception as error:
        raise RuntimeError(f'Cannot read checkpoint {path}; no automatic fallback is attempted') from error
    if payload.get('checkpoint_type') not in ('votemorph_full_volume', 'votemorph_full_volume') or payload.get('format_version') != MODEL_REVISION:
        raise ValueError('This revision needs a newly trained checkpoint; legacy patch/DDP checkpoints are incompatible')
    payload['config']['model']['model'] = payload['config']['model']['model'].replace('votemorph_', 'votemorph_')
    # A checkpoint saved before a setting existed was trained with the legacy value, not with today's default.
    payload['config']['model'] = {**LEGACY_MODEL_FIELDS, **payload['config']['model']}
    label_table(payload['config']['preprocessing']['label_ids'])
    return payload


def restore_rng(payload, generator, device):
    generator.set_state(payload['generator_state'])
    torch.set_rng_state(payload['torch_rng'])
    random.setstate(payload['python_rng'])
    state = payload['numpy_rng']
    np.random.set_state((state[0], np.asarray(state[1], dtype=np.uint32), *state[2:]))
    if device.type == 'cuda' and payload['cuda_rng'] is not None:
        torch.cuda.set_rng_state(payload['cuda_rng'], device)


def environment_info(device, precision):
    from benchmark_core import environment
    return environment(str(device),precision)   # includes torch, numpy and gpu, shared with the baselines
