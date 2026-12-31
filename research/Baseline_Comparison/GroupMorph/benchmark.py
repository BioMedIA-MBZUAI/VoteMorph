import argparse
import json
import sys
from pathlib import Path
from tempfile import mkdtemp


def parser():
    p=argparse.ArgumentParser(description='Synthetic computational benchmark; does not measure registration quality')
    p.add_argument('--model',required=True)
    p.add_argument('--variant')
    p.add_argument('--experiment',default=None)
    p.add_argument('--shape',type=int,nargs=3,default=[64,64,64])
    p.add_argument('--device',default='cuda')
    p.add_argument('--precision',choices=('float32','float16','bfloat16'),default='float32')
    p.add_argument('--batch-size',type=int,default=1)
    p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--repeats',type=int,default=10)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--dice-weight',type=float,default=2.)
    p.add_argument('--phase',choices=('inference','training','both'),default='both')
    p.add_argument('--output-dir',default='experiments/benchmarks')
    p.add_argument('--checkpoint',help='Optional trained checkpoint, including architecture configuration')
    p.add_argument('--evaluation-report',help='Attach measured end-to-end timing from a *-summary.json')
    p.add_argument('--profile-macs',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--niftyreg-bin')
    p.add_argument('--deeds-bin')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if min(args.shape)<16 or args.batch_size<1 or args.threads<1 or args.warmup<0 or args.repeats<1 or args.dice_weight<0:
        raise ValueError('Invalid dimensions, batch size, timing settings or Dice weight')
    root=Path(__file__).resolve().parent
    graph=args.model.lower().startswith('votemorph')
    if (root/'run_baselines.py').is_file() and not graph:
        from run_baselines import REGISTRY
        if args.model not in REGISTRY:raise ValueError(f'Unknown baseline: {args.model}')
        sys.path.insert(0,str(root/REGISTRY[args.model][0]))
    elif graph and not (root/'configuration_data.py').is_file():
        raise ValueError('Run VoteMorph benchmarks from the VoteMorph project')
    from result_schema import atomic_json,slug,checkpoint_info
    from benchmark_core import measure,environment
    output=Path(args.output_dir);output.mkdir(parents=True,exist_ok=True)
    run=Path(mkdtemp(prefix='run_',dir=output))
    report=dict(schema_version=1,model=args.model,variant=args.variant or 'default',experiment=args.experiment,
                protocol=vars(args),environment=environment(args.device,args.precision),synthetic_inputs=True,
                checkpoint=checkpoint_info(args.checkpoint),training=None,inference=None,
                actual_training_duration_seconds=None,end_to_end_evaluation_seconds=None,
                end_to_end_reason='Synthetic model timing excludes dataset loading, prealignment, metrics and saving',
                training_duration_reason='Synthetic steps are not a real training run')
    try:
        import torch
        import numpy as np
        from model_profile import model_information
        torch.set_num_threads(args.threads);torch.manual_seed(args.seed);np.random.seed(args.seed)
        device=torch.device('cpu' if args.model in ('SyN','deedsBCV') else args.device)
        if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; install CUDA-enabled PyTorch or use --device cpu')
        dtype={'float32':torch.float32,'float16':torch.float16,'bfloat16':torch.bfloat16}[args.precision]
        if device.type=='cpu' and dtype!=torch.float32:raise ValueError('Use float32 for CPU comparisons')
        axes=[torch.linspace(-1,1,n,device=device) for n in args.shape]
        grid=torch.stack(torch.meshgrid(*axes,indexing='ij'));dist=grid.square().sum(0)
        fixed=torch.exp(-4*dist)[None,None].repeat(args.batch_size,1,1,1,1)
        moving=torch.roll(fixed,1,2)
        masks=torch.ones_like(fixed,dtype=torch.bool)
        labels=(dist<.45).long()[None,None].repeat(args.batch_size,1,1,1,1)
        sample=dict(fixed=fixed,moving=moving,fixed_mask=masks,moving_mask=masks,
                    affine=torch.eye(4,device=device)[None].repeat(args.batch_size,1,1))
        if args.dice_weight:sample.update(fixed_labels=labels,moving_labels=torch.roll(labels,1,2))
        if graph:
            from configuration_data import ModelConfig,LossConfig
            from model import make_model
            from model.losses import RegistrationLoss
            from registration_common import model_forward,autocast_context,read_checkpoint
            name=args.model
            if args.model.lower() == 'votemorph':
                name=args.variant or 'votemorph_svf'
                if not name.startswith('votemorph_'):name='votemorph_'+name
            mc=ModelConfig(model=name);lc=LossConfig(lam_dice=args.dice_weight)
            if args.experiment:
                from experiments import configured
                mc,lc= configured(name,args.experiment,dice_weight=args.dice_weight)
            if args.checkpoint:
                payload=read_checkpoint(args.checkpoint);mc=ModelConfig(**payload['config']['model']);lc=LossConfig(**payload['config']['loss'])
                if args.experiment:raise ValueError('Use a checkpoint or an experiment preset, not both')
                if tuple(payload['config']['preprocessing']['native_shape'])!=tuple(args.shape):raise ValueError('Requested shape must match checkpoint')
            model=make_model(mc).to(device)
            if args.checkpoint:model.load_state_dict(payload['state_dict'])
            loss=RegistrationLoss(lc,2,mc.model).to(device)
            if lc.lam_dice and 'fixed_labels' not in sample:raise ValueError('Checkpoint Dice loss requires synthetic labels; use --dice-weight 2')
            optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-5)
            config=dict(model='VoteMorph',variant=mc.model,native_shape=args.shape,padded_shape=args.shape)
            report['model_settings']=mc.to_dict();report['loss_settings']=lc.to_dict()
            def predict():
                with autocast_context(device,dtype):return model_forward(model,sample,False)
            def objective():
                with autocast_context(device,dtype):
                    out=model_forward(model,sample,lc.lam_cap>0)
                    reverse=model_forward(model,sample,False,True) if lc.lam_inverse else None
                return loss(out,sample,reverse)['total']
        elif args.model in ('NiftyReg','SyN','LDDMM','deedsBCV'):
            if args.phase=='training':raise ValueError('Classical methods optimize each pair; they have no dataset training phase')
            import nibabel as nib
            from baseline_cli import infer_parser
            from conventional_backends import register
            command=['--device',args.device,'--prealign','none']
            for flag in ('niftyreg_bin','deeds_bin'):
                if getattr(args,flag):command+=['--'+flag.replace('_','-'),getattr(args,flag)]
            options=infer_parser(args.model).parse_args(command)
            if args.model=='NiftyReg':
                options.platform=0 if device.type=='cpu' else 1
                options.gpu_id=device.index or 0
            if args.model in ('SyN','deedsBCV'):
                device=torch.device('cpu');report['environment']=environment('cpu','float32')
            reference=nib.Nifti1Image(fixed[0,0].cpu().numpy(),np.eye(4));reference.header.set_xyzt_units('mm')
            def optimize():
                work=Path(mkdtemp(prefix='case_',dir=run))
                return register(args.model,moving[0,0].cpu().numpy(),fixed[0,0].cpu().numpy(),reference,options,work)
            if args.batch_size!=1:raise ValueError('Classical benchmarks use batch-size=1')
            report['parameters_total']=None;report['parameters_trainable']=None
            report['training']={'status':'not_applicable','reason':'Per-pair optimizer, no learned training phase'}
            report['inference']=measure(optimize,device,args.warmup,args.repeats,profile=False,training=True)
            report['inference'].update(scope='Repeated nonrigid optimization including backend I/O and field conversion',complexity={'gmacs':None,'reason':'Backend operator accounting unsupported'})
            if args.model!='LDDMM':report['inference'].update(peak_allocated_gib=None,peak_reserved_gib=None,memory_scope='External backend GPU memory not measured')
            model=None
        else:
            if args.precision!='float32':raise ValueError('Baseline native training is float32; benchmark with --precision float32')
            from baseline_cli import train_parser
            from baseline_variants import selection
            from baseline_runtime import model_settings,make_model,make_optimizer,predict as prediction,training_terms,read_checkpoint,load_model_state
            settings=train_parser(args.model).parse_args(['--variant',args.variant] if args.variant else [])
            family,variant,name=selection(args.model,args.variant)
            stride=32 if family in ('PVT','ViTVNet','nnFormer','TransMorph','TransMorph_diff','TransMorph_bspl','TransMorph_Bayes','UTSRMorph','TransMatch') else 16
            config=dict(model=family,variant=variant,model_revision=1,native_shape=args.shape,padded_shape=[(n+stride-1)//stride*stride for n in args.shape],
                        lr=settings.lr,smooth_weight=settings.smooth_weight,dice_weight=args.dice_weight,dice_chunk_size=2,label_ids=[0,1])
            config.update(model_settings(args.model,settings))
            if args.checkpoint:
                payload=read_checkpoint(args.checkpoint);config=payload['config']
                if tuple(config['native_shape'])!=tuple(args.shape):raise ValueError('Requested shape must match checkpoint')
                # Synthetic label anatomy is explicitly unrelated to checkpoint label identities.
                config=dict(config,label_ids=[0,1])
            model=make_model(config,device);optimizer=make_optimizer(model,config)
            if args.checkpoint:load_model_state(model,payload['state_dict'])
            report['variant']=config['variant'];report['model_settings']=config
            if config.get('dice_weight',0) and 'fixed_labels' not in sample:
                raise ValueError('Checkpoint Dice loss requires synthetic labels; use --dice-weight 2')
            def predict():return prediction(model,moving,fixed,config)
            def objective():return training_terms(model,moving,fixed,sample,config)['loss']
        if model is not None:
            report.update(model_information(model,config,device))
            report['precision']=args.precision
            if args.phase in ('both','training'):
                model.train()
                scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and dtype==torch.float16)
                def training_step():
                    optimizer.zero_grad(set_to_none=True);value=objective()
                    if not torch.isfinite(value):raise FloatingPointError('Nonfinite synthetic loss')
                    scaler.scale(value).backward();scaler.unscale_(optimizer)
                    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('Nonfinite synthetic gradient')
                    scaler.step(optimizer);scaler.update()
                    return value.detach()
                report['training']=measure(training_step,device,args.warmup,args.repeats,args.profile_macs,True)
            optimizer.zero_grad(set_to_none=True);optimizer.state.clear();model.eval()
            if device.type=='cuda':torch.cuda.empty_cache()
            if args.phase in ('both','inference'):
                report['inference']=measure(predict,device,args.warmup,args.repeats,args.profile_macs)
        if args.evaluation_report:
            data=json.loads(Path(args.evaluation_report).read_text())
            report['end_to_end_evaluation']=dict(source=args.evaluation_report,timing=data.get('timing'),environment=data.get('environment'))
        for phase in ('training','inference'):
            result=report.get(phase)
            if result and result.get('status')=='measured':
                timing=result['timing'];mean=timing['mean_seconds']
                timing['batch_size']=args.batch_size
                timing['throughput_batches_per_second']=1/mean if mean else None
                timing['throughput_cases_per_second']=args.batch_size/mean if mean else None
                timing['amortized_seconds_per_case']=mean/args.batch_size
                timing['latency_scope']='One full batch; case latency equals batch latency only for batch-size=1'
        report['environment']=environment(device,args.precision)
        report['status']='completed'
    except Exception as error:
        report.update(status='failed',error=dict(type=type(error).__name__,message=str(error)))
        atomic_json(run/'benchmark_failure.json',report)
        raise
    destination=run/(slug(report['model'])+'-'+slug(report['variant'])+'-benchmark.json')
    atomic_json(destination,report)
    print(f'Benchmark results: {destination}',flush=True)
    return destination


if __name__=='__main__':main()
