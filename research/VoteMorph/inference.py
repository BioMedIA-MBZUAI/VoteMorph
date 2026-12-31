import math
import time
from pathlib import Path
from tempfile import mkdtemp

import torch

from configuration_data import ModelConfig
from console_reporting import BatchProgress, InferenceRunningMetrics, display_inference_setup, format_inference_results, set_run_context
from evaluation import evaluate_pair, write_results
from model import make_model
from pair_selection import check_disjoint, evaluation_directories, select_pairs, validation_directories
from registration_common import (atomic_json, autocast_context, environment_info, loader_for,
                                  move_batch, read_checkpoint, setup_runtime, sync, model_forward)
from registration_data import RegistrationPairs
from model_profile import model_information, MacCounter, preserve_rng, memory_stats, timing_summary, save_efficiency


def infer(args):
    if not math.isfinite(args.progress_interval) or args.progress_interval <= 0:
        raise ValueError('progress_interval must be finite and positive')
    if args.warmup_steps<0: raise ValueError('warmup-steps must be nonnegative')
    evaluation_started=time.perf_counter()
    payload = read_checkpoint(args.checkpoint)
    config = payload['config']
    explicit = set(getattr(args, 'explicit_options', []))
    for name, value in config.get('data', {}).items():
        if '--' + name.replace('_', '-') not in explicit:
            setattr(args, name, value)
    cell_metrics = config.get('evaluation', {}).get('cell_metrics', False) if args.cell_metrics is None else args.cell_metrics
    model_config = ModelConfig(**config['model'])
    if args.model and args.model != model_config.model:
        raise ValueError(f'Checkpoint is {model_config.model}, not {args.model}')
    if getattr(args, 'symmetric', False) and not model_config.model.endswith('_svf'):
        raise ValueError('--symmetric needs an SVF model: a displacement field has no exact inverse')
    if args.query_chunk is not None:
        model_config.query_chunk = args.query_chunk
        model_config.__post_init__()
    preprocessing = config['preprocessing']
    set_run_context('VoteMorph',model_config.model,config.get('experiment',{}))
    device, dtype, precision = setup_runtime(args, preprocessing['seed'])
    pairs = select_pairs(args, args.split, args.pairs_json, limit=args.limit)
    if not args.allow_training_subjects:
        check_disjoint(config['train_pairs'], pairs, 'Training/inference')
    if args.split == 'val':
        args = validation_directories(args)
    if args.split == 'test':
        check_disjoint(config['val_pairs'], pairs, 'Validation/test')
        args = evaluation_directories(args, pairs)
    root = Path(args.output_dir or f'experiments/{model_config.model}/inference').resolve()
    root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix='run_', dir=root))
    atomic_json(output / 'pairs.json', pairs)
    run_config = {'experiment':config.get('experiment',{}),'model': model_config.to_dict(), 'preprocessing': preprocessing,
                'checkpoint': str(Path(args.checkpoint).resolve()), 'checkpoint_epoch': payload['epoch'],
                'split': args.split, 'cell_metrics': cell_metrics, 'symmetric': bool(getattr(args, 'symmetric', False)), 'uses_training_subjects': args.allow_training_subjects,
                'labels_available': not args.without_labels, 'environment': environment_info(device, precision),
                'data_locations': {'root_dir': str(Path(args.root_dir).resolve()), 'images_dir': args.images_dir,
                                   'masks_dir': args.masks_dir, 'labels_dir': args.labels_dir},
                'registration_timing': 'Synchronized model prediction only; excludes preprocessing and rigid preparation, transfers, metrics, saving and untimed warm-up/profile passes',
                'progress': args.progress, 'progress_interval': args.progress_interval}
    atomic_json(output / 'run_config.json', run_config)
    display_inference_setup(run_config, args, pairs, output)
    print(f'Preparing {args.split} data: {len(pairs)} pairs...', flush=True)
    preparation_start = time.perf_counter()
    dataset = RegistrationPairs(args, pairs, preprocessing, require_labels=not args.without_labels)
    preparation_seconds = time.perf_counter() - preparation_start
    loader = loader_for(dataset, args)
    model = make_model(model_config).to(device)
    model.load_state_dict(payload['state_dict'], strict=True)
    del payload
    model.eval()
    efficiency=model_information(model,dict(model='VoteMorph',variant=model_config.model,native_shape=preprocessing['native_shape'],padded_shape=preprocessing['native_shape']),device)
    efficiency.update(precision=precision,checkpoint=str(Path(args.checkpoint).resolve()),input_source='actual dataset pairs',
                      timing_scope='Synchronized model prediction only; excludes preprocessing and rigid preparation, transfers, metrics, saving and untimed warm-up/profile passes')
    performance=[]
    rows = []
    running_metrics = InferenceRunningMetrics(not args.without_labels)
    phase = {'test': 'Testing', 'val': 'Validation inference', 'train': 'Training-set inference'}[args.split]
    print('Data and model ready. Starting inference.', flush=True)
    try:
        with torch.inference_mode(), BatchProgress(phase, len(loader), enabled=args.progress,
                                                   interval=args.progress_interval, unit='pairs') as bar:
            for batch in loader:
                pair_started=time.perf_counter()
                index = int(batch['index'].item())
                batch = move_batch(batch, device, include_labels=False)
                if not rows:
                    with preserve_rng(device):
                        for warmup in range(max(args.warmup_steps,int(args.profile_macs))):
                            with MacCounter(args.profile_macs and warmup==0) as counter, autocast_context(device,dtype):
                                unused=model_forward(model,batch,False)
                            del unused
                            if warmup==0: efficiency['inference_compute']=dict(counter.result,batch_size=int(batch['fixed'].shape[0]),
                                untimed_passes=max(args.warmup_steps,int(args.profile_macs)),scope='One moving-to-fixed prediction; no backward pass')
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(device)
                sync(device)
                started = time.perf_counter()
                with autocast_context(device, dtype):
                    prediction = model_forward(model, batch, False)
                    if getattr(args, 'symmetric', False):
                        # Average with the inverse of the fixed-to-moving prediction; both passes are timed.
                        backward = model_forward(model, batch, False, True)
                        prediction['U_dense'] = 0.5 * (prediction['U_dense'].float() + model.inverse_displacement(backward))
                        del backward
                sync(device)
                seconds = time.perf_counter() - started
                peak = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else None
                memory=memory_stats(device)
                field = prediction['U_dense'][0].float().cpu().numpy()
                del prediction, batch
                work = output / f'pair_{index:05d}' / 'moving_to_fixed'
                metrics = evaluate_pair(dataset, index, field, work, seconds, peak, cell_metrics)
                metrics.update(timing_scope='network_forward_only_after_warmup',inference_seconds=seconds,
                               inference_gmacs=efficiency.get('inference_compute',{}).get('gmacs'),parameters_total=efficiency.get('parameters_total'),
                               peak_cuda_reserved_gib=memory['peak_reserved_gib'],evaluation_seconds=time.perf_counter()-pair_started)
                atomic_json(work/'metrics.json',metrics)
                performance.append(dict(pair_index=index,inference_seconds=seconds,**memory))
                rows.append(metrics)
                bar.update(**running_metrics.update(metrics))
    except Exception as error:
        atomic_json(output / 'failure.json', {'exception': type(error).__name__, 'message': str(error)})
        raise
    evaluation_seconds = time.perf_counter() - evaluation_started
    efficiency['timing']=timing_summary([r['registration_seconds'] for r in rows])
    for key in ('peak_allocated_gib','peak_reserved_gib'):
        efficiency[key]=max((row[key] for row in performance if row[key] is not None),default=None)
    save_efficiency(output,efficiency,performance,'efficiency_pairs.csv')
    run_config.update(preparation_seconds=preparation_seconds,evaluation_seconds=evaluation_seconds)
    atomic_json(output/'run_config.json',run_config)
    summary=write_results(rows,output,model_config.model,context=run_config,efficiency=efficiency)
    summary.update(preparation_seconds=preparation_seconds,evaluation_seconds=evaluation_seconds,inference_split=args.split)
    console_results = format_inference_results(summary, output, not args.without_labels)
    (output / 'console_results.txt').write_text(console_results + '\n', encoding='utf-8')
    print('\n' + console_results, flush=True)
    return output
