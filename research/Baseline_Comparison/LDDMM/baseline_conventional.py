import json
import time
from pathlib import Path
from tempfile import mkdtemp

from baseline_cli import infer_parser, validate_arguments, configure_threads
from baseline_state import atomic_json, data_locations, split_arguments


def main(model_name, argv=None):
    args=infer_parser(model_name).parse_args(argv)
    validate_arguments(args)
    configure_threads(args)
    import numpy as np
    import torch
    from registration_data import RegistrationPairs, metadata, label_table
    from pair_selection import select_pairs
    from conventional_backends import register
    from evaluation import evaluate_pair,write_results
    from console_reporting import BatchProgress,format_table,set_run_context
    from model_profile import timing_summary
    from benchmark_core import environment
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    set_run_context(model_name,'default')
    evaluation_started=time.perf_counter()
    selected=split_arguments(args)
    pairs=select_pairs(args,args.split,args.pairs_json,limit=args.limit)
    labels=json.loads(Path(args.label_ids_json).read_text()) if args.label_ids_json else None
    table=label_table(labels).tolist()
    reference=metadata(selected,pairs[0]['fixed'],args.labels)
    config=dict(native_shape=list(reference.shape),fixed_basis=reference.affine[:3,:3].tolist(),
                spatial_units=reference.header.get_xyzt_units()[0],label_ids=table,prealign=args.prealign,
                normalization=args.normalization,seed=args.seed)
    output=Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    run=Path(mkdtemp(prefix='run_',dir=output))
    atomic_json(run/'pairs.json',pairs)
    atomic_json(run/'run_config.json',dict(model={'model':model_name},experiment=dict(id=getattr(args,'experiment_id',None),
               description=getattr(args,'experiment_description',None)),preprocessing=config,data_locations=data_locations(selected),
               labels_available=args.labels,cell_metrics=args.cell_metrics,inference_arguments=vars(args),split=args.split))
    preparation_started=time.perf_counter()
    dataset=RegistrationPairs(selected,pairs,config,require_labels=args.labels)
    preparation_seconds=time.perf_counter()-preparation_started
    print('\n'+format_table('BASELINE | CONVENTIONAL REGISTRATION',[
        ('Method',model_name),('Pairs',len(pairs)),('Split',args.split),('Prealignment',args.prealign),
        ('Normalization',args.normalization),('Labels',args.labels),('Output',run)]),flush=True)
    rows=[]
    with BatchProgress('Registration and evaluation',len(pairs),enabled=args.progress,unit='pairs') as progress:
        for index,pair in enumerate(pairs):
            pair_started=time.perf_counter()
            sample=dataset[index]
            work=run/f'pair_{index:05d}'/'moving_to_fixed'
            reference=dataset.references[pair['fixed']]
            started=time.perf_counter()
            flow=register(model_name,sample['moving'][0].numpy(),sample['fixed'][0].numpy(),reference,args,work/'backend')
            elapsed=time.perf_counter()-started
            row=evaluate_pair(dataset,index,flow,work,registration_seconds=elapsed,cell_metrics=args.cell_metrics)
            row['evaluation_seconds']=time.perf_counter()-pair_started
            # same per-pair columns as the learned methods; no network, so no GMACs, parameters or PyTorch GPU memory
            row.update(timing_scope='nonrigid_optimization_and_field_conversion',inference_seconds=elapsed,inference_gmacs=None,
                       parameters_total=None,peak_cuda_reserved_gib=None)
            atomic_json(work/'metrics.json',row)
            rows.append(row)
            progress.update(Dice=row['dice'],HD95=row['hd95'],seconds=f'{elapsed:.1f}')
    run_config=json.loads((run/'run_config.json').read_text())
    actual_device='cpu' if model_name in ('SyN','deedsBCV') or (model_name=='NiftyReg' and args.platform==0) else ('cuda:'+str(args.gpu_id) if model_name=='NiftyReg' else args.device)
    run_config.update(environment=environment(actual_device,'float32'),evaluation_seconds=time.perf_counter()-evaluation_started,
        preparation_seconds=preparation_seconds,timing_scope='Nonrigid per-pair optimization and field conversion; includes backend file exchange, excludes rigid preparation and evaluation')
    efficiency=dict(timing=timing_summary([r['registration_seconds'] for r in rows]),parameters_total=None,parameters_trainable=None,
        inference_compute={'gmacs':None,'reason':'Classical optimizer; operator counting unsupported'},
        memory_scope='External backend memory is not measured by the PyTorch allocator',checkpoint=None,input_source='actual dataset pairs',
        timing_scope=run_config['timing_scope'])
    atomic_json(run/'run_config.json',run_config);atomic_json(run/'efficiency.json',efficiency)
    summary=write_results(rows,run,model_name,context=run_config,efficiency=efficiency)
    print(f'Results: {run}',flush=True)
    return run
