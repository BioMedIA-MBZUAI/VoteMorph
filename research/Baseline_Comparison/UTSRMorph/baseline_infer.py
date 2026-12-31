import json
import time
from pathlib import Path
from tempfile import mkdtemp

from baseline_cli import infer_parser, validate_arguments, configure_threads
from baseline_variants import checkpoint_selection, output_path
from baseline_state import atomic_json, split_arguments


def main(model_name, argv=None):
    args = infer_parser(model_name).parse_args(argv)
    validate_arguments(args)
    configure_threads(args)
    import torch
    from torch.utils.data import DataLoader
    from baseline_runtime import read_checkpoint, make_model, load_model_state, predict
    from registration_data import RegistrationPairs
    from pair_selection import select_pairs, subjects
    from evaluation import evaluate_pair, write_results
    from console_reporting import BatchProgress, format_table, set_run_context
    from baseline_state import PREPROCESSING_KEYS, data_locations
    from model_profile import model_information, warmup_and_count, reset_memory, memory_stats, timed_prediction, timing_summary, save_efficiency
    checkpoint = read_checkpoint(args.checkpoint)
    config = checkpoint_selection(checkpoint['config'], model_name, args.variant)
    model_name = config['model']
    run_name = config['run_name']
    set_run_context(model_name,config['variant'],config.get('experiment',{}))
    evaluation_started=time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.manual_seed(config['seed'])
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(config['seed'])
    selected=split_arguments(args)
    pairs=select_pairs(args,args.split,args.pairs_json,limit=args.limit)
    overlap=sorted(subjects(pairs)&subjects(config['train_pairs']))
    if overlap and not args.allow_training_subjects:
        raise ValueError(f'Evaluation overlaps training subjects: {overlap}; use --allow-training-subjects only for diagnostics')
    if args.split=='test':
        val_overlap=sorted(subjects(pairs)&subjects(config['val_pairs']))
        if val_overlap and not args.allow_training_subjects:
            raise ValueError(f'Testing overlaps model-selection validation subjects: {val_overlap}')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use --device cpu or install a CUDA-enabled PyTorch build')
    output=output_path(args,run_name,'testing')
    output.mkdir(parents=True,exist_ok=True)
    run=Path(mkdtemp(prefix='run_',dir=output))
    # preprocessing and data_locations hold the same fields as VoteMorph's run_config; the full training config is kept separately
    run_config=dict(experiment=config.get('experiment',{}),model={'model':model_name,'variant':config['variant']},
                    preprocessing={key:config[key] for key in PREPROCESSING_KEYS},training_config=config,labels_available=args.labels,
                    cell_metrics=args.cell_metrics,checkpoint=str(Path(args.checkpoint).resolve()),
                    data_locations=data_locations(selected),registration_timing='Synchronized model prediction only; excludes preprocessing and rigid preparation, transfers, metrics, saving and untimed warm-up/profile passes',
                    inference_arguments=vars(args),split=args.split,training_subject_overlap=overlap)
    atomic_json(run/'run_config.json',run_config)
    atomic_json(run/'pairs.json',pairs)
    preparation_started=time.perf_counter()
    dataset=RegistrationPairs(selected,pairs,config,require_labels=args.labels)
    run_config['preparation_seconds']=time.perf_counter()-preparation_started
    loader=DataLoader(dataset,batch_size=1,shuffle=False,num_workers=args.workers,pin_memory=device.type=='cuda')
    model=make_model(config,device)
    load_model_state(model,checkpoint['state_dict'])
    model.eval()
    print('\n'+format_table('BASELINE | INFERENCE',[
        ('Model',model_name), ('Variant',config['variant']), ('Checkpoint',args.checkpoint), ('Pairs',len(pairs)), ('Split',args.split),
        ('Images',str(Path(selected.root_dir)/selected.images_dir)), ('Labels',args.labels),
        ('Device',device), ('Prealignment',config['prealign']), ('Normalization',config['normalization']),
        ('Outputs',run)]),flush=True)
    efficiency=model_information(model,config,device)
    efficiency.update(checkpoint=str(Path(args.checkpoint).resolve()), input_source='actual dataset pairs',
                      timing_scope='Synchronized model prediction only; excludes preprocessing and rigid preparation, transfers, metrics, saving and untimed warm-up/profile passes')
    from benchmark_core import environment
    run_config['environment']=environment(str(device),'float32')
    performance=[]
    rows=[]
    with torch.no_grad(), BatchProgress('Inference and evaluation',len(loader),enabled=args.progress,unit='pairs') as progress:
        for sample in loader:
            pair_started=time.perf_counter()
            index=int(sample['index'][0])
            moving,fixed=sample['moving'].to(device),sample['fixed'].to(device)
            if not rows:
                efficiency['inference_compute']=warmup_and_count(model,moving,fixed,config,device,args.warmup_steps,args.profile_macs)
            reset_memory(device)
            (warped,flow),elapsed=timed_prediction(model,moving,fixed,config,device)
            memory=memory_stats(device)
            row=evaluate_pair(dataset,index,flow[0].cpu().numpy(),run/f'pair_{index:05d}'/'moving_to_fixed',
                              registration_seconds=elapsed,peak_memory_gib=memory['peak_allocated_gib'],cell_metrics=args.cell_metrics)
            row.update(timing_scope='network_forward_only_after_warmup', variant=config['variant'],
                       inference_seconds=elapsed, inference_gmacs=efficiency['inference_compute']['gmacs'],
                       parameters_total=efficiency['parameters_total'], peak_cuda_reserved_gib=memory['peak_reserved_gib'])
            row['evaluation_seconds']=time.perf_counter()-pair_started
            performance.append(dict(pair_index=index,inference_seconds=elapsed,**memory))
            del warped,flow,moving,fixed
            atomic_json(run/f'pair_{index:05d}'/'moving_to_fixed'/'metrics.json',row)
            rows.append(row)
            progress.update(Dice=row['dice'],HD95=row['hd95'],SSIM=f'{row["ssim"]:.5f}' if row['ssim'] is not None else 'N/A')
    efficiency['timing']=timing_summary([row['inference_seconds'] for row in performance])
    efficiency['peak_allocated_gib']=max((row['peak_allocated_gib'] for row in performance if row['peak_allocated_gib'] is not None),default=None)
    efficiency['peak_reserved_gib']=max((row['peak_reserved_gib'] for row in performance if row['peak_reserved_gib'] is not None),default=None)
    save_efficiency(run,efficiency,performance,'efficiency_pairs.csv')
    run_config['evaluation_seconds']=time.perf_counter()-evaluation_started
    atomic_json(run/'run_config.json',run_config)
    summary=write_results(rows,run,run_name,context=run_config,efficiency=efficiency)
    print('\n'+format_table('MODEL | EFFICIENCY', [('Variant',config['variant']), ('Parameters',efficiency['parameters_total']),
        ('Inference GMACs (supported ops)',efficiency['inference_compute']['gmacs']), ('Inference mean seconds',efficiency['timing']['mean_seconds']),
        ('Peak allocated GiB',efficiency['peak_allocated_gib']), ('Peak reserved GiB',efficiency['peak_reserved_gib'])]),flush=True)
    print(f'Results: {run}',flush=True)
    return run
