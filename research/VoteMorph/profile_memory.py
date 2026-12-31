import argparse
import json
import math
import time
from dataclasses import fields
from pathlib import Path
from tempfile import mkdtemp

from configuration_data import LossConfig, MODEL_NAMES, ModelConfig
from votemorph_cli import add_dataclass_arguments


def tensor_estimates(shape, config):
    result = []
    for name, stride, neighbours in config.levels:
        nodes = math.prod(math.ceil(size / stride) for size in shape)
        k = min(neighbours, nodes)
        result.append({'level': name, 'nodes': nodes, 'neighbours': k,
                       'legacy_dense_boolean_mask_gib': nodes ** 2 / 2 ** 30,
                       'legacy_dense_fp32_scores_gib': 4 * config.heads * nodes ** 2 / 2 ** 30,
                       'sparse_full_fp32_scores_gib': 4 * config.heads * nodes * k / 2 ** 30,
                       'chunk_fp32_scores_mib': 4 * config.heads * min(nodes, config.query_chunk) * k / 2 ** 20})
    return {'note': 'Individual tensor sizes; these are not predicted peak training memory',
            'levels': result, 'one_dense_fp32_field_gib': 3 * math.prod(shape) * 4 / 2 ** 30}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Measure a complete synthetic full-volume forward/backward/optimizer step')
    parser.add_argument('--model', choices=MODEL_NAMES, default='votemorph_svf')
    add_dataclass_arguments(parser, ModelConfig, skip=('model',))
    add_dataclass_arguments(parser, LossConfig)
    parser.add_argument('--shape', nargs=3, type=int, default=(160, 224, 192))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--precision', choices=('auto', 'float32', 'float16', 'bfloat16'), default='auto')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--num-classes', type=int, default=36)
    parser.add_argument('--output-dir', default='experiments/memory_profiles')
    parser.add_argument('--estimate-only', action='store_true')
    args = parser.parse_args(argv)
    config = ModelConfig(**{field.name: getattr(args, field.name) for field in fields(ModelConfig)})
    if min(args.shape) < 2 or args.num_classes < 2:
        raise ValueError('Use three spatial dimensions >= 2 and at least two label classes')
    estimates = tensor_estimates(args.shape, config)
    if args.estimate_only:
        print(json.dumps(estimates, indent=2))
        return estimates
    import torch
    from model import make_model
    from model.losses import RegistrationLoss
    from registration_common import autocast_context, environment_info, setup_runtime, sync
    args.workers = 0
    device, dtype, precision = setup_runtime(args, 42)
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=config.model + '_', dir=root))
    report = {'model': config.to_dict(), 'shape': args.shape, 'environment': environment_info(device, precision),
              'estimates': estimates, 'scope': 'Random full-volume images and labels; includes forward, loss, backward, first Adam step',
              'stages': []}
    def stage(name):
        report['stages'].append({'name': name,
                                 'allocated_gib': torch.cuda.memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else None,
                                 'reserved_gib': torch.cuda.memory_reserved(device) / 2 ** 30 if device.type == 'cuda' else None,
                                 'peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else None})
    try:
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        model = make_model(config).to(device).train()
        loss_config = LossConfig(**{field.name: getattr(args, field.name) for field in fields(LossConfig)})
        loss = RegistrationLoss(loss_config, args.num_classes, config).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and dtype == torch.float16)
        shape = (1, 1, *args.shape)
        batch = {'fixed': torch.rand(shape, device=device), 'moving': torch.rand(shape, device=device),
                 'fixed_mask': torch.ones(shape, device=device, dtype=torch.bool),
                 'moving_mask': torch.ones(shape, device=device, dtype=torch.bool),
                 'fixed_labels': torch.randint(0, args.num_classes, shape, device=device),
                 'moving_labels': torch.randint(0, args.num_classes, shape, device=device)}
        affine = torch.eye(4, device=device)[None]
        batch['affine'] = affine
        report['loss_config'] = loss_config.to_dict()
        handles = [model.enc.register_forward_hook(lambda *unused: stage('feature_encoder_return')),
                   *[module.register_forward_hook(lambda *unused: stage('attention_return')) for module in model.cross_modules.values()]]
        sync(device)
        start = time.perf_counter()
        with autocast_context(device, dtype):
            prediction = model(batch['fixed'], batch['moving'], affine, compute_capacity=loss_config.lam_cap > 0,
                               fixed_mask=batch['fixed_mask'], moving_mask=batch['moving_mask'])
            reverse = (model(batch['moving'], batch['fixed'], affine, compute_capacity=False,
                             fixed_mask=batch['moving_mask'], moving_mask=batch['fixed_mask']) if loss_config.lam_inverse else None)
        stage('model_forward')
        values = loss(prediction, batch, reverse)
        if not torch.isfinite(values['total']):
            raise FloatingPointError('Nonfinite profiling loss')
        stage('loss')
        scaler.scale(values['total']).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        stage('backward')
        scaler.step(optimizer)
        scaler.update()
        sync(device)
        stage('optimizer_step')
        report.update(status='passed', seconds=time.perf_counter() - start, loss=float(values['total'].detach()))
        for handle in handles:
            handle.remove()
    except Exception as error:
        report.update(status='failed', exception=type(error).__name__, message=str(error))
        (output / 'memory_profile.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        print(f'Profile failed; report: {output / "memory_profile.json"}', flush=True)
        raise
    (output / 'memory_profile.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f'Profile passed; report: {output / "memory_profile.json"}', flush=True)
    return output


if __name__ == '__main__':
    main()
