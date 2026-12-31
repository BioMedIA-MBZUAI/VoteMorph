import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from baseline_variants import BASE_LEARNED, VXM_VARIANTS, TM_CONFIGS, UTSR_CONFIGS, MODET_CONFIGS, selection
from baseline_cli import add_profiling, LEARNED, CONVENTIONAL, SIMILARITY_CHOICES, add_data, add_preprocessing

REGISTRY = {
    'VoxelMorph': ('VoxelMorph','train_vxm.py','infer.py'),
    **{name: ('VoxelMorph',f'train_{name}.py',f'infer_{name}.py') for name in VXM_VARIANTS},
    'VoxelMorph-diff': ('VoxelMorph-diff','train_vxm_diff.py','infer.py'),
    'CycleMorph': ('CycleMorph','train_CycleMorph.py','infer.py'),
    'MIDIR': ('MIDIR','train_MIDIR.py','infer.py'),
    **{name: ('Baseline_Transformers',f'train_{name}.py',f'infer_{name}.py') for name in ('PVT','ViTVNet','nnFormer')},
    **{name: ('TransMorph',f'train_{name}.py',f'infer_{name}.py') for name in (*TM_CONFIGS,'TransMorph_diff','TransMorph_bspl','TransMorph_Bayes')},
    **{name: ('UTSRMorph',f'train_{name}.py',f'infer_{name}.py') for name in UTSR_CONFIGS},
    **{name: ('ModeTv2',f'train_{name}.py',f'infer_{name}.py') for name in MODET_CONFIGS},
    **{name: (name,f'train_{name}.py',f'infer_{name}.py') for name in ('OTMorph','GroupMorph','TransMatch','GMF')},
    **{name: (name,None,f'infer_{name}.py') for name in CONVENTIONAL},
}


def parser():
    cli=argparse.ArgumentParser(description='One baseline configuration per model; serial training followed by best-checkpoint evaluation',formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_data(cli)
    add_preprocessing(cli)
    add_profiling(cli)
    cli.add_argument('--all-variants',action='store_true',help='Run every supplied variant once; VoxelMorph is the VxmDense_2 entry')
    cli.add_argument('--projects-dir',default=str(Path(__file__).resolve().parent),help='Directory containing the project folders')
    cli.add_argument('--models',nargs='+',choices=list(REGISTRY),default=[*BASE_LEARNED,*CONVENTIONAL],help='Models/variants in execution order; defaults retain the original 16-model campaign')
    cli.add_argument('--phase',choices=('all','train','test','smoke'),default='all',help='Training, testing, both, or smoke checks')
    cli.add_argument('--train-pairs-json',help='Explicit training pairs')
    cli.add_argument('--val-pairs-json',help='Explicit validation pairs')
    cli.add_argument('--test-pairs-json',nargs='+',help='Explicit testing pairs; with several files each gets its own testing_<file stem> folder')
    cli.add_argument('--epochs',type=int,default=200,help='Maximum total training epochs')
    cli.add_argument('--patience',type=int,default=10,help='Early-stopping validation checks')
    cli.add_argument('--cell-metrics',action=argparse.BooleanOptionalAction,default=True,help='Compute the six-tetrahedron cell folding metric when testing')
    cli.add_argument('--val-every',type=int,default=1,help='Validation interval')
    cli.add_argument('--batch-size',type=int,default=1,help='Training batch size')
    cli.add_argument('--dice-weight','--lam-dice',type=float,default=0.,help='Additional soft Dice supervision weight (weakly supervised track); the default 0 is the unsupervised objective')
    cli.add_argument('--no-dice-loss',action='store_const',const=0.,dest='dice_weight',default=argparse.SUPPRESS)
    cli.add_argument('--sim-loss',choices=SIMILARITY_CHOICES,default='mse',help='Image similarity for every learned model; mse is the original objective')
    cli.add_argument('--sim-weight',type=float,default=1.,help='Multiplier on the image similarity term')
    cli.add_argument('--smooth-weight',type=float,help='Override every learned model smoothness weight; omitted keeps each native default')
    cli.add_argument('--model-lr',action='append',default=[],metavar='MODEL=LR',help='Learning rate for one model only (repeatable), e.g. UTSRMorph=0.0002')
    cli.add_argument('--model-smooth-weight',action='append',default=[],metavar='MODEL=WEIGHT',help='Smoothness weight for one model only (repeatable); overrides --smooth-weight for it')
    cli.add_argument('--syn-metric',choices=('meansquares','CC','mattes','demons'),help='Override the SyN similarity metric; omitted keeps its default')
    for name in ('niftyreg','syn','lddmm','deeds'):
        cli.add_argument(f'--{name}-flags',default='',help=f'Extra flags for the {name} test command, one quoted string (e.g. task-specific published settings)')
    cli.add_argument('--sim-alpha',type=float,default=.5,help='Hybrid LNCC weight')
    cli.add_argument('--lncc-window',type=int,default=9,help='LNCC window for lncc/hybrid')
    from training_control import add_control_arguments
    add_control_arguments(cli)
    cli.add_argument('--output-root',default='experiments/baselines',help='Campaign parent; one subdirectory per model')
    cli.add_argument('--no-resume',action='store_true',help='Require fresh training output folders')
    cli.add_argument('--no-labels',action='store_true',help='Testing without segmentations; validation is controlled separately by --validation-labels')
    cli.add_argument('--dry-run',action='store_true',help='Print commands without loading models or starting work')
    cli.add_argument('--niftyreg-bin',help='Override the NiftyReg executable directory')
    cli.add_argument('--deeds-bin',help='Override the deedsBCV executable directory')
    cli.add_argument('--platform',type=int,choices=(0,1),default=1,help='NiftyReg CPU (0) or CUDA (1)')
    cli.add_argument('--gpu-id',type=int,default=0,help='NiftyReg CUDA device index')
    return cli


def commands(args, model):
    project,train_file,infer_file=REGISTRY[model]
    location=Path(args.projects_dir).expanduser().resolve()/project
    output=Path(args.output_root).expanduser().resolve()/model
    common=['--root-dir',str(Path(args.root_dir).expanduser().resolve()),'--dataset-json',args.dataset_json,
            '--cache-dir',str(Path(args.cache_dir).expanduser().resolve()),'--device',args.device,
            '--workers',str(args.workers),'--threads',str(args.threads)]
    for prefix in ('','val-','test-'):
        for item in ('images','masks','labels'):
            flag=prefix+item+'-dir'
            common+=['--'+flag,getattr(args,flag.replace('-','_'))]
    if not args.progress: common.append('--no-progress')
    prep=['--prealign',args.prealign,'--normalization',args.normalization,'--seed',str(args.seed)]
    if args.label_ids_json: prep+=['--label-ids-json',str(Path(args.label_ids_json).expanduser().resolve())]
    def manifest(flag,path):
        return [flag,str(Path(path).expanduser().resolve())] if path else []
    profiling=['--profile-macs' if args.profile_macs else '--no-profile-macs','--warmup-steps',str(args.warmup_steps)]
    result=[]
    if args.phase=='smoke':
        command=[sys.executable,str(location/'smoke_test.py'),'--model',model,*common,*prep,
                 '--output-dir',str(output/'smoke')]
        command+=manifest('--train-pairs-json',args.train_pairs_json)+manifest('--val-pairs-json',args.val_pairs_json)
        if model == 'NiftyReg' and args.niftyreg_bin: command += ['--niftyreg-bin',args.niftyreg_bin]
        if model == 'deedsBCV' and args.deeds_bin: command += ['--deeds-bin',args.deeds_bin]
        if train_file: command+=[*profiling,'--dice-weight',str(args.dice_weight),'--sim-loss',args.sim_loss]
        return [(location,command)]
    if train_file and args.phase in ('all','train'):
        command=[sys.executable,str(location/train_file),*common,*prep,'--epochs',str(args.epochs),
                 '--patience',str(args.patience),'--val-every',str(args.val_every),'--batch-size',str(args.batch_size),
                 '--dice-weight',str(args.dice_weight),'--output-dir',str(output/'training')]
        command+=['--sim-loss',args.sim_loss,'--sim-weight',str(args.sim_weight),'--sim-alpha',str(args.sim_alpha),'--lncc-window',str(args.lncc_window)]
        if args.smooth_weight is not None: command+=['--smooth-weight',str(args.smooth_weight)]
        # Per-model published values (e.g. a learning rate one paper uses on one dataset); later flags win.
        for flag,values in (('--lr',args.model_lr),('--smooth-weight',args.model_smooth_weight)):
            if model in values: command+=[flag,str(values[model])]
        command+=manifest('--train-pairs-json',args.train_pairs_json)+manifest('--val-pairs-json',args.val_pairs_json)
        command+=['--no-resume'] if args.no_resume else ['--resume','auto']
        command+=profiling
        for flag in ('scheduler','scheduler-patience','scheduler-factor','scheduler-cooldown','min-lr','min-delta','lr-grace','monitor','validation-labels','experiment-id','experiment-description'):
            value=getattr(args,flag.replace('-','_'))
            if value is not None:command+=['--'+flag,str(value)]
        result.append((location,command))
    if args.phase in ('all','test'):
        tests=args.test_pairs_json or [None]
        for pairs,checkpoint in [(pairs,'best.pt' if train_file else None) for pairs in tests]:
            folder='testing'+('_'+Path(pairs).stem if len(tests)>1 else '')
            command=[sys.executable,str(location/infer_file),*common,'--split','test','--output-dir',str(output/folder)]
            command+=manifest('--test-pairs-json',pairs)
            if train_file: command+=['--checkpoint',str(output/'training'/checkpoint),*profiling]
            else: command+=prep
            if args.no_labels: command.append('--no-labels')
            command.append('--cell-metrics' if args.cell_metrics else '--no-cell-metrics')
            if model=='NiftyReg':
                command+=['--platform',str(args.platform),'--gpu-id',str(args.gpu_id)]
                if args.niftyreg_bin: command+=['--niftyreg-bin',args.niftyreg_bin]
            if model=='deedsBCV' and args.deeds_bin: command+=['--deeds-bin',args.deeds_bin]
            if model=='SyN' and args.syn_metric: command+=['--syn-metric',args.syn_metric]
            extra={'NiftyReg':args.niftyreg_flags,'SyN':args.syn_flags,'LDDMM':args.lddmm_flags,'deedsBCV':args.deeds_flags}.get(model,'')
            command+=shlex.split(extra)
            result.append((location,command))
    return result


def main(argv=None):
    args=parser().parse_args(argv)
    for option in ('model_lr','model_smooth_weight'):
        values={}
        for item in getattr(args,option):
            name,_,value=item.partition('=')
            if name not in REGISTRY or not value: raise ValueError(f'--{option.replace("_","-")} expects MODEL=VALUE with a known model, got {item!r}')
            values[name]=float(value)
        setattr(args,option,values)
    if args.all_variants: args.models=[name for name in REGISTRY if name != 'VxmDense_2']
    identities=[selection(name)[:2] if name in LEARNED else (name,name) for name in args.models]
    if len(set(identities)) != len(identities): raise ValueError('Duplicate variant: VoxelMorph and VxmDense_2 select the same architecture')
    if len(set(args.models))!=len(args.models): raise ValueError('Each model may appear only once')
    plan=[(model,location,command) for model in args.models for location,command in commands(args,model)]
    for model,location,command in plan:
        print(f'\n[{model}] {shlex.join(command)}',flush=True)
        if not args.dry_run:
            if not Path(command[1]).is_file(): raise FileNotFoundError(command[1])
            subprocess.run(command,cwd=location,check=True)
    if not args.dry_run:
        print(f'Baseline phase completed: {Path(args.output_root).expanduser().resolve()}',flush=True)


if __name__=='__main__':
    main()
