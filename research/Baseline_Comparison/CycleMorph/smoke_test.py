import argparse
import gc
import json
import math
from pathlib import Path
from tempfile import mkdtemp

from baseline_variants import selection
from baseline_cli import add_profiling, LEARNED, CONVENTIONAL, add_data, add_preprocessing
from baseline_state import atomic_json


def main(argv=None, default_model=None):
    parser=argparse.ArgumentParser(description='Full pipeline smoke test: 3 training pairs, 2 validation pairs, 1 epoch, inference on 2 validation pairs')
    parser.add_argument('--model',choices=(*LEARNED,*CONVENTIONAL),default=default_model,required=default_model is None)
    add_data(parser)
    add_preprocessing(parser)
    add_profiling(parser)
    parser.add_argument('--variant')
    parser.add_argument('--dice-weight',type=float,default=2.)
    parser.add_argument('--sim-loss',default='mse',help='Learned-model image similarity (see baseline training --sim-loss)')
    parser.add_argument('--train-pairs-json')
    parser.add_argument('--val-pairs-json')
    parser.add_argument('--output-dir',default='experiments/smoke')
    parser.add_argument('--niftyreg-bin')
    parser.add_argument('--deeds-bin')
    args=parser.parse_args(argv)
    if args.model in LEARNED:
        _,_,run_name=selection(args.model,args.variant)
    else:
        if args.variant: parser.error('Conventional methods have no neural variant')
        run_name=args.model
    output=Path(args.output_dir).expanduser().resolve()/run_name
    output.mkdir(parents=True,exist_ok=True)
    run=Path(mkdtemp(prefix='run_',dir=output))
    common=['--root-dir',args.root_dir,'--dataset-json',args.dataset_json,'--device',args.device,
            '--cache-dir',args.cache_dir,'--workers',str(args.workers),'--threads',str(args.threads)]
    for prefix in ('','val-','test-'):
        for item in ('images','masks','labels'):
            flag=prefix+item+'-dir'
            common += ['--'+flag,getattr(args,flag.replace('-','_'))]
    if not args.progress: common.append('--no-progress')
    preprocessing=['--prealign',args.prealign,'--normalization',args.normalization,'--seed',str(args.seed)]
    if args.label_ids_json: preprocessing+=['--label-ids-json',args.label_ids_json]
    if args.model in LEARNED:
        common+=['--profile-macs' if args.profile_macs else '--no-profile-macs','--warmup-steps',str(args.warmup_steps)]
        if args.variant: common+=['--variant',args.variant]
        from baseline_train import main as train
        from baseline_infer import main as infer
        training=common+preprocessing+['--dice-weight',str(args.dice_weight),'--sim-loss',args.sim_loss,'--epochs','1','--patience','10','--train-limit','3','--val-limit','2',
                  '--batch-size','1','--output-dir',str(run/'training')]
        for name in ('train','val'):
            value=getattr(args,name+'_pairs_json')
            if value: training+=['--'+name+'-pairs-json',value]
        best=train(args.model,training)
        gc.collect()
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        testing=common+['--checkpoint',str(best),'--split','val','--limit','2','--output-dir',str(run/'testing')]
    else:
        from baseline_conventional import main as infer
        testing=common+preprocessing+['--split','val','--limit','2','--output-dir',str(run/'testing')]
        best=None
        if args.model == 'SyN': testing += ['--syn-iterations','5','2','0']
        if args.model == 'LDDMM': testing += ['--niter','2']
        if args.model == 'NiftyReg':
            testing += ['--max-iterations','5','--platform','0' if args.device == 'cpu' else '1']
            if args.niftyreg_bin: testing += ['--niftyreg-bin',args.niftyreg_bin]
        if args.model == 'deedsBCV' and args.deeds_bin: testing += ['--deeds-bin',args.deeds_bin]
    if args.val_pairs_json: testing+=['--test-pairs-json',args.val_pairs_json]
    inference=infer(args.model,testing)
    if best is not None:
        for report in (run/'training'/'efficiency.json', run/'training'/'efficiency_epochs.csv', inference/'efficiency.json', inference/'efficiency_pairs.csv'):
            if not report.is_file(): raise RuntimeError(f'Missing efficiency report: {report}')
    from result_schema import read_summary
    summary=read_summary(inference)
    if summary['pairs']!=2 or not math.isfinite(summary['dice_mean']):
        raise RuntimeError('Smoke inference must evaluate two labeled pairs with finite Dice')
    for key in ('hd95_mean','assd_mean','ssim_mean','psnr_mean'):
        if key not in summary: raise RuntimeError(f'Missing metric {key}')
    for index in range(2):
        folder=inference/f'pair_{index:05d}'/'moving_to_fixed'
        for name in ('warped_image.nii.gz','warped_labels.nii.gz','displacement.nii.gz','jacobian.nii.gz','metrics.json'):
            if not (folder/name).is_file(): raise RuntimeError(f'Missing output {folder/name}')
    atomic_json(run/'smoke_result.json',dict(status='passed',model=args.model,best_checkpoint=str(best) if best else None,
                                            inference_dir=str(inference),pairs=2,epochs=1 if best else 0))
    print(f'Smoke test passed: {run}',flush=True)
    return run


if __name__=='__main__':
    main()
