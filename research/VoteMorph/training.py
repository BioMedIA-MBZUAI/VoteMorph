import os
import json
import math
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from augmentation import augment_batch
from configuration_data import COMPUTE_ONLY_FIELDS, LossConfig, ModelConfig
from console_reporting import BatchProgress, display_training_setup, set_run_context, log_message
from model import make_model
from model.losses import RegistrationLoss
from pair_selection import check_disjoint, check_pair_files, select_pairs, validation_directories
from registration_common import (atomic_json, autocast_context, environment_info, loader_for,
    loss_config_from_args, model_config_from_args, move_batch, read_checkpoint, restore_rng,
    save_checkpoint, setup_runtime, sync, validate, write_history, model_forward, display_epoch)
from registration_data import RegistrationPairs, label_table, metadata
from training_control import (TrainingControl, control_settings, select_checkpoint,
    prepare_fresh_directory, validation_uses_labels, experiment_metadata)
from model_profile import MacCounter, model_information, reset_memory, memory_stats, save_efficiency


def normalized_options(options):
    return {('--' + o[5:] if o.startswith('--no-') else o) for o in options}


def write_training_result(output, model, epochs, settings, control, stopped):
    """Write training_result.json (same keys as the baselines'); return the selected checkpoint (best.pt)."""
    selected=output/'best.pt'
    atomic_json(output/'training_result.json',dict(status='completed',
        model=model,epoch=epochs,epochs_completed=epochs,monitor=settings['monitor'],best_metric=control.best,
        best_dice=control.best if settings['monitor']=='dice' else None,stop_reason='early_stopping' if stopped else 'epoch_limit',
        checkpoint=str(selected),best_checkpoint=str(selected),
        training_control=control.state_dict()))
    return selected


def train(args, expected_model=None):
    if args.batch_size != 1 or args.epochs < 1 or args.val_every < 1 or args.save_every < 0:
        raise ValueError('Use batch-size=1 and positive epoch/validation intervals')
    if not all(math.isfinite(x) for x in (args.lr,args.weight_decay,args.grad_clip,args.progress_interval)) or args.lr <= 0 or min(args.weight_decay,args.grad_clip) < 0 or args.progress_interval <= 0:
        raise ValueError('Invalid optimizer or progress settings')
    if not 0 <= args.seed < 2**32:
        raise ValueError('Invalid seed or folding tolerance')
    explicit = normalized_options(args.explicit_options)
    explicit_resume = args.resume not in (None, 'auto')
    output = Path(args.output_dir or (Path(args.resume).parent if explicit_resume else f'experiments/{args.model}/training')).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output/'training.lock'), timeout=0):
        path = select_checkpoint(output, args.resume)
        payload = read_checkpoint(path) if path else None
        if payload is None:
            prepare_fresh_directory(output)
        elif not (output/'best.pt').is_file() and payload.get('best_dice') is not None and math.isfinite(payload['best_dice']):
            raise FileNotFoundError('Resume requires the companion best.pt; copy the complete run directory')
        return _train(args, expected_model, output, payload, explicit)


def _train(args, expected_model, output, payload, explicit):
    if payload:
        config = payload['config']
        for key,value in config.get('data',{}).items():
            if '--'+key.replace('_','-') not in explicit:
                setattr(args,key,value)
        model_config, loss_config = ModelConfig(**config['model']), LossConfig(**config['loss'])
        if expected_model and expected_model != model_config.model:
            raise ValueError('Checkpoint model differs from entry point')
        memory = set(COMPUTE_ONLY_FIELDS)
        # Reject scientific overrides that differ; equal explicit options are safe for campaign resume.
        for cls, instance in ((ModelConfig,model_config),(LossConfig,loss_config)):
            for field in fields(cls):
                flag = '--'+field.name.replace('_','-')
                supplied = flag in explicit or (field.name=='lam_dice' and ('--dice-weight' in explicit or '--no-dice-loss' in args.explicit_options))
                if supplied and hasattr(args,field.name):
                    value=getattr(args,field.name)
                    if field.name in memory:
                        setattr(instance,field.name,value)
                    elif value != getattr(instance,field.name):
                        raise ValueError(f'Resume cannot change {flag}; start a new output directory')
            instance.__post_init__()
        preprocessing=config['preprocessing']
        train_pairs,val_pairs=config['train_pairs'],config['val_pairs']
        for name in ('prealign','normalization','seed'):
            if '--'+name in explicit and getattr(args,name)!=preprocessing[name]:
                raise ValueError(f'Resume cannot change {name}')
        for split,pairs in (('train',train_pairs),('val',val_pairs)):
            manifest=getattr(args,split+'_pairs_json')
            if manifest and select_pairs(args,split,manifest,ratio=args.train_ratio if split=='train' else 1.0,limit=getattr(args,split+'_limit')) != pairs:
                raise ValueError(f'Resume cannot change {split} pairs')
        augmentation=config.get('augmentation',dict(enabled=False,strength=1.0))
        if ('--augment' in explicit and args.augment!=augmentation['enabled']) or ('--augment-strength' in explicit and args.augment_strength!=augmentation['strength']):
            raise ValueError('Resume cannot change the augmentation; start a new output directory')
        config['model'],config['loss']=model_config.to_dict(),loss_config.to_dict()
    else:
        model_config,loss_config=model_config_from_args(args),loss_config_from_args(args)
        train_pairs=select_pairs(args,'train',args.train_pairs_json,args.train_ratio,args.train_limit)
        val_pairs=select_pairs(args,'val',args.val_pairs_json,limit=args.val_limit)
        train_labels=bool(loss_config.lam_dice or args.train_metrics)
        reference=metadata(args,train_pairs[0]['fixed'],require_labels=train_labels)
        labels=label_table(json.loads(Path(args.label_ids_json).read_text()) if args.label_ids_json else None)
        preprocessing=dict(prealign=args.prealign,normalization=args.normalization,seed=args.seed,native_shape=list(reference.shape),
            fixed_basis=reference.affine[:3,:3].tolist(),label_ids=labels.tolist(),spatial_units=reference.header.get_xyzt_units()[0])
        augmentation=dict(enabled=bool(args.augment),strength=args.augment_strength)
        if not 0<args.augment_strength<=3: raise ValueError('augment-strength must be in (0, 3]')
        config=dict(model=model_config.to_dict(),loss=loss_config.to_dict(),preprocessing=preprocessing,
                    train_pairs=train_pairs,val_pairs=val_pairs,augmentation=augmentation,
                    optimizer=dict(lr=args.lr,weight_decay=args.weight_decay,scheduler=args.scheduler!='none'),experiment=experiment_metadata(args))
    check_disjoint(train_pairs,val_pairs,'Training/validation')
    val_args=validation_directories(args)
    train_labels=bool(loss_config.lam_dice or args.train_metrics)
    val_labels=validation_uses_labels(val_args,val_pairs)
    # Saved label/monitor policies are restored unless explicitly overridden compatibly.
    if payload and 'validation_labels' in config and '--validation-labels' not in explicit:
        val_labels=config['validation_labels']
    check_pair_files(args,train_pairs,'Training',train_labels)
    check_pair_files(val_args,val_pairs,'Validation',val_labels)
    if args.label_ids_json and payload and json.loads(Path(args.label_ids_json).read_text())!=preprocessing['label_ids']:
        raise ValueError('Resume cannot change the label vocabulary')
    settings=control_settings(args,val_labels)
    old_control=payload.get('training_control') if payload else None
    if old_control:
        saved=dict(old_control['settings'])
        flags={'scheduler':'scheduler','scheduler_patience':'scheduler-patience','factor':'scheduler-factor',
               'cooldown':'scheduler-cooldown','min_lr':'min-lr','min_delta':'min-delta','patience':'patience','grace':'lr-grace'}
        for key,flag in flags.items():
            if '--'+flag in explicit: saved[key]=settings[key]
        if '--monitor' in explicit and saved['monitor']!=settings['monitor']:
            raise ValueError('Resume cannot change the monitor; start a new run')
        settings=saved
    if settings['monitor']=='dice' and not val_labels:
        raise ValueError('Saved Dice monitor requires validation labels')
    device,dtype,precision=setup_runtime(args,preprocessing['seed'])
    if (model_config.use_mm or loss_config.physical_regularization) and preprocessing['spatial_units']!='mm':
        raise ValueError('Physical graph/regularization settings require millimeter units')
    if augmentation['enabled'] and (model_config.use_mm or loss_config.physical_regularization):
        raise ValueError('Augmentation resamples in voxel space; it is not available with physical (mm) graph coordinates or regularization')
    config.update(environment=environment_info(device,precision),validation_labels=val_labels,training_labels=train_labels,
                  controls=settings,training_controls=vars(args).copy(),evaluation={'cell_metrics':args.cell_metrics})
    config['data']={key:getattr(args,key) for key in ('root_dir','images_dir','masks_dir','labels_dir','val_images_dir','val_masks_dir','val_labels_dir','dataset_json','cache_dir')}
    config.setdefault('experiment',experiment_metadata(args))
    set_run_context('VoteMorph',model_config.model,config['experiment'])
    atomic_json(output/'config.json',config)
    atomic_json(output/'train_pairs.json',train_pairs); atomic_json(output/'val_pairs.json',val_pairs)
    training=RegistrationPairs(args,train_pairs,preprocessing,require_labels=train_labels)
    validation=RegistrationPairs(val_args,val_pairs,preprocessing,require_labels=val_labels)
    generator=torch.Generator().manual_seed(preprocessing['seed'])
    train_loader=loader_for(training,args,True,generator); val_loader=loader_for(validation,args)
    model=make_model(model_config).to(device)
    criterion=RegistrationLoss(loss_config,len(preprocessing['label_ids']),model_config).to(device)
    val_loss=LossConfig(**loss_config.to_dict())
    if not val_labels: val_loss.lam_dice=0.0
    val_criterion=RegistrationLoss(val_loss,len(preprocessing['label_ids']),model_config).to(device)
    opt=config['optimizer']
    optimizer=torch.optim.AdamW(model.parameters(),lr=opt['lr'],weight_decay=opt['weight_decay'])
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and dtype==torch.float16)
    start,history=0,[]
    if payload:
        model.load_state_dict(payload['state_dict'],strict=True);optimizer.load_state_dict(payload['optimizer'])
        if payload.get('scaler'): scaler.load_state_dict(payload['scaler'])
        start,history=payload['epoch'],payload.get('history',[])
        restore_rng(payload,generator,device)
        if old_control is None:
            old_control=dict(best=payload.get('best_dice'),bad_checks=payload.get('stale_epochs',0),checks=start,
                             scheduler=payload.get('scheduler'))
            log_message('Migrating legacy stopping counters; current documented scheduler defaults apply')
    control=TrainingControl(optimizer,settings,old_control)
    config['controls']=control.settings
    config['optimizer']['scheduler']=control.settings['scheduler']!='none'
    if payload and (start>=args.epochs or control.stopped):
        selected=output/'best.pt'
        if not selected.is_file(): raise FileNotFoundError(f'Completed run is missing {selected}')
        # Rewritten so runs finished under older code get the current keys.
        write_training_result(output,model_config.model,start,settings,control,control.stopped)
        log_message(f'Training already complete at epoch {start}; selected checkpoint {selected}')
        return selected
    display_training_setup(config,args,device,precision,output,start,learning_rate=optimizer.param_groups[0]['lr'])
    info_config=dict(model='VoteMorph',variant=model_config.model,native_shape=preprocessing['native_shape'],padded_shape=preprocessing['native_shape'])
    efficiency=model_information(model,info_config,device)
    efficiency['precision']=precision
    measured=json.loads((output/'efficiency.json').read_text()).get('epochs',[]) if payload and (output/'efficiency.json').is_file() else []
    measured=[r for r in measured if r['epoch']<=start]
    def save(name,epoch):
        config['training_control_state']=control.state_dict()
        save_checkpoint(output/name,model,optimizer,control.scheduler,scaler,config,epoch,
                        control.best if control.best is not None else -float('inf'),control.bad_checks,history,generator)
        log_message(f'Checkpoint saved: {output/name} (epoch {epoch})')
    stopped=False
    try:
        for epoch in range(start+1,args.epochs+1):
            model.train();criterion.train();optimizer.zero_grad(set_to_none=True)
            reset_memory(device);sync(device);started=time.perf_counter()
            sums={key:0.0 for key in (*criterion.names,'total')}
            training_scores=[]
            with BatchProgress('Training',len(train_loader),epoch,args.epochs,args.progress,args.progress_interval) as bar:
                for batch in train_loader:
                    batch=move_batch(batch,device)
                    if augmentation['enabled']: batch=augment_batch(batch,augmentation['strength'])
                    optimizer.zero_grad(set_to_none=True)
                    with MacCounter(getattr(args,'profile_macs',True) and os.environ.get('GM_PROFILE_MACS','1')!='0' and epoch==start+1 and bar.completed==0) as counter:
                        with autocast_context(device,dtype):
                            prediction=model_forward(model,batch,loss_config.lam_cap>0)
                            reverse=model_forward(model,batch,False,True) if loss_config.lam_inverse else None
                        losses=criterion(prediction,batch,reverse)
                        if not torch.isfinite(losses['total']): raise FloatingPointError('Nonfinite training loss')
                        scaler.scale(losses['total']).backward();scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(),args.grad_clip or float('inf'),error_if_nonfinite=True)
                    scaler.step(optimizer);scaler.update()
                    if counter.result.get('status')!='disabled': efficiency['training_compute']=dict(counter.result,batch_size=int(batch['fixed'].shape[0]),scope='forward, loss and backward; excludes optimizer')
                    for key,value in losses.items(): sums[key]+=float(value.detach())
                    if args.train_metrics:
                        from evaluation_metrics import absent_label_rule,dice_scores,skipped_labels,warp_numpy
                        field=prediction['U_dense'][0].detach().float().cpu().numpy()
                        moving_labels,fixed_labels=batch['moving_labels'][0,0].cpu().numpy(),batch['fixed_labels'][0,0].cpu().numpy()
                        warped_labels=warp_numpy(moving_labels,field,order=0)
                        skip=skipped_labels(moving_labels,fixed_labels,len(preprocessing['label_ids']),absent_label_rule(args.root_dir,args.dataset_json))
                        score,_=dice_scores(warped_labels,fixed_labels,len(preprocessing['label_ids']),skip)
                        if score is not None:training_scores.append(score)
                    bar.update(loss=f'{sums["total"]/(bar.completed+1):.6f}',lr=f'{optimizer.param_groups[0]["lr"]:.3e}')
                    del prediction,reverse,losses,batch
            sync(device);seconds=time.perf_counter()-started;memory=memory_stats(device)
            train_values={key:value/len(train_loader) for key,value in sums.items()}
            train_values['metric_dice']=float(np.mean(training_scores)) if training_scores else None
            validation_values={};event={'improved':False};val_seconds=None;val_memory={}
            if epoch%args.val_every==0 or epoch==args.epochs:
                reset_memory(device);vs=time.perf_counter()
                validation_values=validate(model,val_criterion,val_loader,device,dtype,args.cell_metrics,
                    epoch=epoch,epochs=args.epochs,progress=args.progress,progress_interval=args.progress_interval)
                val_seconds=time.perf_counter()-vs;val_memory=memory_stats(device)
                monitor=validation_values['dice' if settings['monitor']=='dice' else 'loss_total']
                event=control.update(monitor)
                if event['lr_reduced']: log_message(f'Learning rate reduced: {event["old_lr"]} -> {event["new_lr"]}; validation {settings["monitor"]}={monitor:.6f}')
            row=dict(epoch=epoch,loss=train_values['total'],**{'loss_'+k:train_values[k] for k in criterion.names},
                training_dice=train_values.get('metric_dice'),validation_dice=validation_values.get('dice'),validation_loss=validation_values.get('loss_total'),
                validation_nonpositive_jacobian=validation_values.get('nonpositive_jacobian'),
                validation_cell_fold_fraction=validation_values.get('cell_fold_fraction'),
                validation_cell_fold_fraction_brain=validation_values.get('cell_fold_fraction_brain'),
                validation_log_jacobian_std_positive_brain=validation_values.get('log_jacobian_std_positive_brain'),
                lr=optimizer.param_groups[0]['lr'],training_seconds=seconds,validation_seconds=val_seconds,
                peak_cuda_memory_gib=memory['peak_allocated_gib'],peak_cuda_reserved_gib=memory['peak_reserved_gib'],
                validation_peak_cuda_memory_gib=val_memory.get('peak_allocated_gib'),bad_validations=control.bad_checks)
            history.append(row);write_history(output/'history.csv',history)
            measured.append(dict(epoch=epoch,training_seconds=seconds,**memory))
            efficiency.update(epochs=measured,total_measured_training_seconds=sum(r['training_seconds'] for r in measured))
            save_efficiency(output,efficiency,measured,'efficiency_epochs.csv')
            save('last.pt',epoch)
            if event['improved']: save('best.pt',epoch)
            if args.save_every and epoch%args.save_every==0: save(f'epoch_{epoch:04d}.pt',epoch)
            display_epoch(epoch,args.epochs,train_values,validation_values,row['lr'],seconds,
                (memory['peak_allocated_gib'],val_memory.get('peak_allocated_gib')),(len(train_pairs),len(val_pairs)),
                control,event['improved'],val_seconds)
            if control.stopped:
                stopped=True;log_message(f'Early stopping: {control.bad_checks} validation checks without {settings["monitor"]} improvement; {control.since_lr} checks since LR reduction')
                break
    except (Exception,KeyboardInterrupt) as error:
        atomic_json(output/'failure.json',{'exception':type(error).__name__,'message':str(error)})
        raise
    return write_training_result(output,model_config.model,history[-1]['epoch'],settings,control,stopped)
