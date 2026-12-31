"""Synthetic end-to-end checks. Real models run only when dependencies are installed."""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp


def main(argv=None):
    p=argparse.ArgumentParser(description='Run isolated model smoke checks or dependency-light regression checks')
    p.add_argument('--model',default=None,help='One name, comma-separated names, or all')
    p.add_argument('--experiments',default=None,help='VoteMorph experiment IDs, comma-separated')
    p.add_argument('--device',default='cpu')
    p.add_argument('--shape',nargs=3,type=int,default=[64,64,64])
    p.add_argument('--output-dir',default='experiments/smoke_checks')
    p.add_argument('--checks-only',action='store_true')
    p.add_argument('--internal',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--niftyreg-bin');p.add_argument('--deeds-bin')
    args=p.parse_args(argv)
    root=Path(__file__).resolve().parent
    if args.checks_only:
        suite=root/'tests_revision'
        if not suite.is_dir():suite=root.parent/'tests_revision'
        result=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(suite),'-v'],cwd=root)
        if result.returncode:raise SystemExit(result.returncode)
        return
    graph=(root/'configuration_data.py').is_file()
    if graph:
        from configuration_data import MODEL_NAMES
        available=MODEL_NAMES;default='votemorph_svf'
    else:
        if not (root/'run_baselines.py').is_file():sys.path.insert(0,str(root.parent))
        from run_baselines import REGISTRY
        available=[n for n in REGISTRY if n!='VxmDense_2'];default='VoxelMorph'
    chosen=list(available) if args.model=='all' else (args.model or default).split(',')
    if any(m not in available for m in chosen):p.error('Unknown model selection')
    exps=args.experiments.split(',') if args.experiments else [None]
    if args.experiments and not graph:p.error('Baseline comparisons do not use VoteMorph experiment IDs')
    output=Path(args.output_dir).resolve();output.mkdir(parents=True,exist_ok=True)
    if not args.internal:
        run=Path(mkdtemp(prefix='run_',dir=output));results=[]
        for model in chosen:
            for exp in exps:
                destination=run/(model+'_'+str(exp or 'default'))
                cmd=[sys.executable,str(Path(__file__).resolve()),'--model',model,'--device',args.device,
                     '--shape',*map(str,args.shape),'--output-dir',str(destination),'--internal']
                if exp:cmd+=['--experiments',exp]
                for flag in ('niftyreg_bin','deeds_bin'):
                    if getattr(args,flag):cmd+=['--'+flag.replace('_','-'),getattr(args,flag)]
                result=subprocess.run(cmd,cwd=root)
                report=destination/'smoke_result.json'
                results.append(json.loads(report.read_text()) if report.is_file() else {'model':model,'status':'failed','returncode':result.returncode})
        (run/'smoke_results.json').write_text(json.dumps(results,indent=2))
        print(f'Smoke results: {run}',flush=True)
        if any(r['status']!='passed' for r in results):raise SystemExit(1)
        return
    model=chosen[0];exp=exps[0];record={'model':model,'experiment':exp,'device':args.device,'checks':[]}
    def call(command):
        subprocess.run([sys.executable,*map(str,command)],cwd=root,check=True)
    try:
        missing=[m for m in ('torch','nibabel','scipy','numpy') if importlib.util.find_spec(m) is None]
        if missing:raise ModuleNotFoundError('Install required dependencies before model smoke checks: '+', '.join(missing))
        from synthetic_data import make_synthetic_dataset
        from result_schema import read_summary
        if not graph:
            project,train_file,infer_file=REGISTRY[model];location=root/project if (root/project).is_dir() else root
        else:
            location=root;train_file=f'train_{model}.py';infer_file=f'infer_{model}.py'
        if not train_file:
            fixture=make_synthetic_dataset(output/'fixture',tuple(args.shape))
            command=[location/'smoke_test.py','--model',model,'--root-dir',fixture,'--device',args.device,
                     '--prealign','none','--label-ids-json',fixture/'label_ids.json','--output-dir',output/'conventional']
            for flag in ('niftyreg_bin','deeds_bin'):
                if getattr(args,flag):command+=['--'+flag.replace('_','-'),getattr(args,flag)]
            call(command);record['checks'].append('conventional two-pair registration and evaluation')
        else:
            for dice in (2.,0.):
                case=output/f'dice_{dice:g}';fixture=make_synthetic_dataset(case/'fixture',tuple(args.shape))
                if not dice:
                    # Remove only labels generated inside this isolated synthetic fixture.
                    import shutil
                    for suffix in ('Tr','Val'):shutil.rmtree(fixture/('labels'+suffix))
                training=case/'training';training.mkdir(parents=True);(training/'preexisting.txt').write_text('must be preserved')
                common=['--root-dir',fixture,'--device',args.device,'--workers','0','--threads','2']
                options=['--prealign','none','--normalization','robust','--label-ids-json',fixture/'label_ids.json',
                         '--dice-weight',str(dice),'--epochs','1','--patience','10','--output-dir',training]
                if graph:
                    from experiments import configured
                    from run_experiments import option_list
                    from dataclasses import asdict
                    mc,lc=configured(model,exp or 'E01',dice_weight=dice,base_ch=4,feat_ch=8,depth=2,heads=2,query_chunk=32,
                                     fine_k=8,coarse_k=4,finer_k=4,intra_k=4)
                    options+=option_list(asdict(mc))+option_list(asdict(lc))+['--precision','float32','--save-every','0']
                call([location/train_file,*common,*options])
                if not list((training/'previous_attempts').rglob('preexisting.txt')):raise AssertionError('Previous files were not preserved')
                call([location/train_file,*common,'--resume',training/'last.pt','--epochs','2','--output-dir',training])
                import torch
                ckpt=torch.load(training/'last.pt',map_location='cpu',weights_only=True)
                completed=ckpt['epoch'] if graph else ckpt['epoch']+1
                if completed!=2 or not ckpt.get('training_control'):raise AssertionError('Resume epoch/control state missing')
                test=[location/infer_file,*common,'--checkpoint',training/'best.pt','--test-pairs-json',fixture/'registration_test.json',
                      '--output-dir',case/'testing']
                if graph:test+=['--precision','float32']
                call(test)
                result=next((case/'testing').glob('run_*'));summary=read_summary(result)
                if summary['pairs']!=2 or 'log_jacobian_std_positive_brain_mean' not in summary:raise AssertionError('Missing evaluation metrics or pairs')
                import math
                if not math.isfinite(summary['dice_mean']):raise AssertionError('Nonfinite test Dice')
                structured=json.loads(next(result.glob('*-summary.json')).read_text())
                for key in ('model','run','evaluation','registration_quality','jacobian_and_deformation','computational_complexity','memory','timing','environment','per_case_results'):
                    if key not in structured:raise AssertionError(f'Missing summary section: {key}')
                if not next(result.glob('*-cases.csv')).is_file():raise AssertionError('No case CSV')
                record['checks'].append(f'Dice {dice:g}: train, validate, preserve old folder, checkpoint, resume, labeled test, JSON and CSV')
            bench=[root/'benchmark.py','--model',model,'--device',args.device,'--shape',*args.shape,
                   '--phase','inference','--warmup','1','--repeats','2','--output-dir',output/'benchmark']
            if exp:bench+=['--experiment',exp]
            call(bench);record['checks'].append('standalone inference benchmark')
        record['status']='passed'
    except Exception as error:
        record.update(status='blocked' if isinstance(error,(ModuleNotFoundError,FileNotFoundError)) else 'failed',
                      error={'type':type(error).__name__,'message':str(error)})
    (output/'smoke_result.json').write_text(json.dumps(record,indent=2))
    print(f'{model} {exp or ""}: {record["status"].upper()}'+(': '+record['error']['message'] if 'error' in record else ''),flush=True)
    if record['status']!='passed':raise SystemExit(1)


if __name__=='__main__':main()
