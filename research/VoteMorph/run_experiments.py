import os
import json
import hashlib
import shlex
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from configuration_data import COMPUTE_ONLY_FIELDS,NAME_NEUTRAL_DEFAULTS,MODEL_NAMES,ModelConfig,LossConfig
from experiments import EXPERIMENTS,GROUPS,configured,definition as preset
from votemorph_cli import training_parser

# Experiment lam_jac values are written for this base weight; --jac-weight rescales them per dataset.
JAC_REFERENCE=LossConfig.__dataclass_fields__['lam_jac'].default
ORDER=('votemorph_disp','votemorph_svf','votemorph_coarsetofine_disp','votemorph_coarsetofine_svf','votemorph_coarsetofinest_disp','votemorph_coarsetofinest_svf')


def parser():
    p=training_parser()
    p.description='VoteMorph experiments: each variation across selected models before the next variation'
    p.add_argument('--models',default='all',help='all, fine, coarsetofine, coarsetofinest, or comma-separated model names')
    p.add_argument('--experiments',default='core',help='core (E01-E09), extension (E10-E12), matching (E13-E16), combined (E17-E20), ablation (E21-E23), all, or comma-separated IDs; join presets with + to combine them (e.g. E04+E13)')
    p.add_argument('--jac-weight',type=float,default=JAC_REFERENCE,help='Dataset base Jacobian weight; experiments that set lam_jac are scaled by jac-weight/%g' % JAC_REFERENCE)
    p.add_argument('--seeds',default='42')
    p.add_argument('--phase',choices=('train','test','all'),default='all')
    p.add_argument('--project-dir',default=str(Path(__file__).resolve().parent))
    p.add_argument('--output-root',default='experiments/ablation_v2')
    p.add_argument('--test-pairs-json',nargs='+',help='Test pair files; with several, each gets its own testing_<split>_<file stem> folder')
    p.add_argument('--eval-split',choices=('val','test'),default='test')
    p.add_argument('--test-images-dir',default='imagesTs');p.add_argument('--test-masks-dir',default='masksTs');p.add_argument('--test-labels-dir',default='labelsTs')
    p.add_argument('--without-labels',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--inverse-weight',type=float,default=.01)
    p.add_argument('--symmetric',action='store_true',help='Test the SVF models with symmetric inference (forward field averaged with the inverted reverse prediction); results go to testing folders ending in _symmetric. Displacement models are tested the standard way')
    p.add_argument('--model-lam-diff',action='append',default=[],metavar='MODEL=VALUE',
                   help='Diffusion weight for one model, overriding --lam-diff for it; repeatable, the last value per model wins')
    p.set_defaults(prealign='none',normalization='robust',norm='group',feature_scale=2,base_ch=16,dice_chunk=2)
    p.set_defaults(patience=10)
    return p


def option_list(mapping):
    result=[]
    for key,value in mapping.items():
        if value is None:continue
        flag='--'+key.replace('_','-')
        result += [flag if value else '--no-'+key.replace('_','-')] if isinstance(value,bool) else [flag,str(value)]
    return result


def main(argv=None):
    arguments=list(sys.argv[1:] if argv is None else argv)
    args=parser().parse_args(arguments)
    if args.patience<0 or args.lr<=0 or args.lam_dice<0 or args.epochs<1:raise ValueError('Invalid epochs, LR, patience or Dice weight')
    if not args.jac_weight>=0:raise ValueError('Invalid Jacobian weight')
    explicit={a.split('=')[0] for a in arguments if a.startswith('--')}
    if args.output_dir:raise ValueError('Campaigns use --output-root; --output-dir is for a single direct training run')
    ids=[i for item in args.experiments.split(',') for i in GROUPS.get(item,[item])]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate experiment ID')
    for i in ids:preset(i)   # raises on an unknown ID or combination
    ids=[i for i in EXPERIMENTS if i in ids]+[i for i in ids if i not in EXPERIMENTS]   # presets in their order, then the + combinations
    selector=args.models
    models=list(ORDER) if selector=='all' else list(ORDER[:2]) if selector=='fine' else [m for m in ORDER if m.startswith('votemorph_'+selector+'_')] if selector in ('coarsetofine','coarsetofinest') else selector.split(',')
    if any(m not in MODEL_NAMES for m in models):raise ValueError('Invalid model selection')
    models=[m for m in ORDER if m in models]
    given={k for k in (*ModelConfig.__dataclass_fields__,*LossConfig.__dataclass_fields__)
           if k!='model' and ('--'+k.replace('_','-') in explicit or '--no-'+k.replace('_','-') in explicit)}
    if 'lam_jac' in given and '--jac-weight' in explicit:raise ValueError('Pass --jac-weight or --lam-jac, not both')
    per_model_diff={}
    for item in args.model_lam_diff:
        name,_,value=item.partition('=');name=name
        if name not in MODEL_NAMES or not value:raise ValueError(f'--model-lam-diff expects MODEL=VALUE with a VoteMorph model, got {item}')
        per_model_diff[name]=float(value)
        if not per_model_diff[name]>=0:raise ValueError(f'Invalid diffusion weight in --model-lam-diff {item}')
    # An explicit flag would silently replace the setting an experiment tests; refuse it before any run starts.
    for experiment in ids:
        for model in models:
            definition=preset(experiment)
            clash=sorted((given|({'lam_diff'} if model in per_model_diff else set()))&(set(definition['changes'])|set(definition.get('model_changes',{}).get(model,{})))-{'norm'})
            if clash:raise ValueError(f'{experiment} sets {", ".join(clash)} for {model}; drop the explicit flag'
                                      +(' and use --inverse-weight' if 'lam_inverse' in clash else '')+(' and use --jac-weight' if 'lam_jac' in clash else ''))
    seeds=[int(s) for s in args.seeds.split(',')]
    root=Path(args.root_dir).expanduser().resolve();project=Path(args.project_dir).resolve()
    augmentation=dict(augment=True,augment_strength=args.augment_strength) if args.augment else {}
    data={k:getattr(args,k) for k in ('device','precision','workers','threads','progress','progress_interval','images_dir','masks_dir','labels_dir','val_images_dir','val_masks_dir','val_labels_dir','dataset_json','cache_dir')}
    data['root_dir']=str(root)
    data['cache_dir']=str(Path(args.cache_dir).resolve())
    training={k:getattr(args,k) for k in ('epochs','patience','lr','weight_decay','grad_clip','val_every','scheduler','scheduler_patience','scheduler_factor','scheduler_cooldown','min_lr','min_delta','lr_grace','monitor','validation_labels','prealign','normalization','label_ids_json')}
    training.update(augmentation)
    if args.smoke:training.update(epochs=1,train_limit=3,val_limit=2)
    training.update(train_pairs_json=str(Path(args.train_pairs_json).resolve()) if args.train_pairs_json else str(root/'registration_train.json'),
                    val_pairs_json=str(Path(args.val_pairs_json).resolve()) if args.val_pairs_json else str(root/'registration_val.json'))
    campaign=Path(args.output_root).resolve()/f'e{training["epochs"]}_lr{args.lr:g}_dice{args.lam_dice:g}_fs{args.feature_scale}_b{args.base_ch}_c{args.feat_ch}_{args.precision}'
    for experiment in ids:
        definition=preset(experiment)
        for model in models:
            if definition['changes'].get('finest_stage') and 'coarsetofinest' not in model:
                print(f'\n{experiment} | {model} | skipped: the stride-1 stage exists only for the coarsetofinest models',flush=True);continue
            # Campaign-wide settings a preset may replace (E14 widens feat_ch); explicit flags win over everything.
            defaults={key:getattr(args,key) for key in ('feature_scale','base_ch','feat_ch','norm','query_chunk','dice_chunk')}
            overrides={key:getattr(args,key) for key in given}
            if model in per_model_diff:overrides['lam_diff']=per_model_diff[model]
            if 'lam_jac' not in given:
                defined=definition.get('model_changes',{}).get(model,{}).get('lam_jac',definition['changes'].get('lam_jac',JAC_REFERENCE))
                overrides['lam_jac']=round(defined*args.jac_weight/JAC_REFERENCE,6)
            if 'lam_inverse' in definition['changes']:overrides['lam_inverse']=args.inverse_weight
            mc,lc=configured(model,experiment,args.lam_dice,defaults,**overrides)
            symmetric=args.symmetric and model.endswith('_svf')   # a displacement field has no exact inverse
            for seed in seeds:
                # The run name carries a hash of everything that defines the result; compute-only settings stay out,
                # so a run keeps its folder when only the chunk size or the checkpointing changes.
                signature=json.dumps(dict(model={k:v for k,v in asdict(mc).items() if k not in COMPUTE_ONLY_FIELDS and not (k in NAME_NEUTRAL_DEFAULTS and v==NAME_NEUTRAL_DEFAULTS[k])},
                                          loss={k:v for k,v in asdict(lc).items() if k not in COMPUTE_ONLY_FIELDS and not (k in NAME_NEUTRAL_DEFAULTS and v==NAME_NEUTRAL_DEFAULTS[k])},
                                          prealign=args.prealign,normalization=args.normalization,weight_decay=args.weight_decay,
                                          **({'augmentation':augmentation} if augmentation else {})),sort_keys=True)
                name=f'{experiment.replace("+","-")}_{definition["name"]}_'+hashlib.sha256(signature.encode()).hexdigest()[:8]
                work=campaign/model/name/f'seed{seed}';train_dir=work/'training'
                manifests=(args.test_pairs_json or [str(root/'registration_test.json')]) if args.eval_split=='test' else [training['val_pairs_json']]
                tests=[(m,'best.pt',work/(f'testing_{args.eval_split}'+('_'+Path(m).stem if len(manifests)>1 else '')+('_symmetric' if symmetric else '')))
                       for m in manifests]
                test_dirs=[t for _,_,t in tests]
                print(f'\n{experiment} | {model} | seed {seed} | {definition["hypothesis"]}\nTraining: {train_dir}\n'+'\n'.join(f'Testing: {t}' for t in test_dirs),flush=True)
                train=[sys.executable,'-u',str(project/f'train_{model}.py'),*option_list(data),*option_list(training),
                       *option_list(asdict(mc)),*option_list(asdict(lc)), '--seed',str(seed),'--experiment-id',experiment,
                       '--experiment-description',definition['hypothesis'],'--output-dir',str(train_dir),'--save-every','0','--cell-metrics']
                train+=['--no-resume'] if args.resume is None else ['--resume',str(args.resume)]
                infer_data={**data,**{k:getattr(args,k) for k in ('test_images_dir','test_masks_dir','test_labels_dir')}}
                infers=[[sys.executable,'-u',str(project/f'infer_{model}.py'),*option_list(infer_data),'--checkpoint',str(train_dir/c),
                         '--pairs-json',str(Path(m).resolve()),'--split',args.eval_split,'--output-dir',str(t),'--cell-metrics',
                         *(['--symmetric'] if symmetric else []),*(['--without-labels'] if args.without_labels else []),*(['--limit','2'] if args.smoke else [])]
                        for m,c,t in tests]
                commands=([train] if args.phase in ('all','train') else [])+(infers if args.phase in ('all','test') else [])
                for cmd in commands:
                    print(shlex.join(cmd),flush=True)
                    if not args.dry_run:
                        work.mkdir(parents=True,exist_ok=True)
                        (work/'experiment.json').write_text(json.dumps(dict(id=experiment,**definition,model=asdict(mc),loss=asdict(lc),seed=seed),indent=2))
                        # Inherit the real terminal. No tee pipe that changes isatty() and breaks live progress.
                        subprocess.run(cmd,cwd=project,check=True)
                # A finished preset run (training and testing) goes to the results store; a failed copy never stops the campaign.
                sync=project.parent/'task_recipes'/'sync_results.sh'
                has_store=os.environ.get('RESULTS_SYNC_TARGET') or sync.with_name('results_sync.conf').is_file()
                if commands and not args.dry_run and args.phase in ('all','test') and sync.is_file() and has_store:
                    # In the background: the copy can take minutes and the GPU would sit idle meanwhile.
                    # RESULTS_SYNC_FOREGROUND=1 restores the blocking copy. The log is written beside the run folder, not inside it, so it is not part of the copy.
                    if os.environ.get('RESULTS_SYNC_FOREGROUND')=='1':subprocess.call(['bash',str(sync),str(work)])
                    else:
                        with open(work.parent/f'sync_results_{work.name}.log','ab') as log:
                            subprocess.Popen(['bash',str(sync),str(work)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
                        print(f'>>> sync_results: copying {work} in the background (log: {work.parent}/sync_results_{work.name}.log)',flush=True)


if __name__=='__main__':main()
