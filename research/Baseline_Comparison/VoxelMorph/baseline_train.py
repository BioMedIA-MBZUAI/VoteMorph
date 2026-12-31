import csv
import json
import random
import time
from pathlib import Path

from baseline_cli import train_parser, validate_arguments, configure_threads
from baseline_variants import selection, checkpoint_selection, output_path
from baseline_state import EarlyStopping, atomic_json, legacy_bad_validations


def write_training_result(output, model_name, epochs, control, settings):
    """Write training_result.json (same keys as VoteMorph's)."""
    atomic_json(output/'training_result.json',dict(model=model_name,status='completed',epoch=epochs,epochs_completed=epochs,checkpoint=str(output/'best.pt'),
                stop_reason='early_stopping' if control.stopped else 'epoch_limit',best_dice=control.best if settings['monitor']=='dice' else None,
                best_checkpoint=str(output/'best.pt'),
                training_control=control.state_dict(),monitor=settings['monitor'],best_metric=control.best))


def main(model_name, argv=None):
    parser = train_parser(model_name)
    import sys
    arguments = list(sys.argv[1:] if argv is None else argv)
    explicit = {v.split('=')[0] for v in arguments if v.startswith('--')}
    args = parser.parse_args(arguments)
    from training_control import TrainingControl, control_settings, select_checkpoint, prepare_fresh_directory, validation_uses_labels, experiment_metadata
    entry_name = model_name
    model_name, variant, run_name = selection(entry_name, args.variant)
    validate_arguments(args, training=True)
    configure_threads(args)
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from filelock import FileLock
    from baseline_runtime import model_settings, make_model, make_optimizer, load_model_state, read_checkpoint, predict, training_terms, sample_masks
    from similarity_losses import image_similarity
    from registration_data import RegistrationPairs, label_table, metadata
    from pair_selection import select_pairs, validation_directories, check_disjoint, check_pair_files
    from evaluation import validation_registration_scores
    from console_reporting import (BatchProgress, format_table, set_run_context, log_message, context_label, metric_row,
                                   print_epoch_report, selection_status_rows, validation_metric_rows)
    from model_profile import MacCounter, model_information, reset_memory, memory_stats, synchronize, save_efficiency
    output = (Path(args.resume).expanduser().resolve().parent if args.resume not in (None,'auto') and args.output_dir is None else output_path(args, run_name, 'training'))
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / 'training.lock'), timeout=0):
        resume = select_checkpoint(output,args.resume)
        checkpoint = read_checkpoint(resume) if resume else None
        if not checkpoint: prepare_fresh_directory(output)
        elif not (output/'best.pt').is_file():
            raise FileNotFoundError('Resume requires the saved best.pt beside last.pt; copy the complete run folder or explicitly resume best.pt in its own directory')
        device = torch.device(args.device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable; install the appropriate PyTorch build or use --device cpu')
        torch.set_num_threads(args.threads)
        seed = checkpoint['config']['seed'] if checkpoint else args.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        val_args = validation_directories(args)
        if checkpoint:
            config = checkpoint_selection(checkpoint['config'], entry_name, args.variant, training=True)
            config.setdefault('dice_weight', 0.)
            config.setdefault('dice_chunk_size', args.dice_chunk_size)
            if explicit & {'--dice-weight','--lam-dice','--no-dice-loss'} and config['dice_weight'] != args.dice_weight:
                raise ValueError('Resume restores the Dice weight; start a new output directory for a different objective')
            for key, default in (('sim_loss', 'mse'), ('sim_weight', 1.0), ('sim_alpha', 0.5), ('lncc_window', 9)):
                config.setdefault(key, default)
                if '--' + key.replace('_', '-') in explicit and config[key] != getattr(args, key):
                    raise ValueError(f'Resume restores {key}={config[key]}; start a new output directory for a different similarity')
            train_pairs, val_pairs = config['train_pairs'], config['val_pairs']
            pair_selection_settings = config.get('pair_selection', config.get('training_arguments', {}))
            config.setdefault('pair_selection', {key: pair_selection_settings.get(key) for key in ('train_ratio','train_limit','val_limit')})
            for split, path in (('train', args.train_pairs_json), ('val', args.val_pairs_json)):
                ratio = (pair_selection_settings.get('train_ratio') or 1.0) if split == 'train' else 1.0
                limit = pair_selection_settings.get(split + '_limit')
                if path and select_pairs(args, split, path, ratio=ratio, limit=limit) != config[split + '_pairs']:
                    raise ValueError(f'Resume must use checkpoint {split} pairs')
            if args.train_limit is not None or args.val_limit is not None:
                raise ValueError('Resume restores saved pairs; remove pair limits')
        else:
            train_pairs = select_pairs(args, 'train', args.train_pairs_json, args.train_ratio, args.train_limit)
            val_pairs = select_pairs(args, 'val', args.val_pairs_json, limit=args.val_limit)
            check_disjoint(train_pairs, val_pairs, 'Training/validation')
            labels = json.loads(Path(args.label_ids_json).read_text()) if args.label_ids_json else None
            table = label_table(labels).tolist()
            reference = metadata(args, train_pairs[0]['fixed'], require_labels=bool(args.dice_weight))
            stride = 32 if model_name in ('PVT','ViTVNet','nnFormer','TransMorph','TransMorph_diff','TransMorph_bspl','TransMorph_Bayes','UTSRMorph','TransMatch') else 16
            config = dict(model=model_name, variant=variant, run_name=run_name, model_revision=1, native_shape=list(reference.shape),
                          fixed_basis=reference.affine[:3,:3].tolist(), spatial_units=reference.header.get_xyzt_units()[0],
                          padded_shape=[((n+stride-1)//stride)*stride for n in reference.shape],
                          prealign=args.prealign, normalization=args.normalization, label_ids=table, seed=seed,
                          lr=args.lr, smooth_weight=args.smooth_weight, dice_weight=args.dice_weight,
                          sim_loss=args.sim_loss, sim_weight=args.sim_weight, sim_alpha=args.sim_alpha, lncc_window=args.lncc_window,
                          dice_chunk_size=args.dice_chunk_size, batch_size=args.batch_size,
                          train_pairs=train_pairs, val_pairs=val_pairs)
            config.update(model_settings(entry_name, args))
            # Swin windows follow the grid: the published (5,6,7) is 160x192x224 divided by 32, so other grids use shape/32.
            if 'window_size' in config.get('architecture', {}):
                config['architecture']['window_size'] = [n // 32 for n in config['padded_shape']]
                config['window_rule'] = 'padded_shape/32'
            config['experiment']=experiment_metadata(args)
            config['pair_selection'] = dict(train_ratio=args.train_ratio, train_limit=args.train_limit, val_limit=args.val_limit)
        check_disjoint(train_pairs, val_pairs, 'Training/validation')
        train_labels=bool(config['dice_weight'])
        val_labels=validation_uses_labels(val_args,val_pairs)
        if checkpoint and 'validation_labels' in config and '--validation-labels' not in explicit:
            val_labels=config['validation_labels']
        check_pair_files(args, train_pairs, 'Training',train_labels)
        check_pair_files(val_args, val_pairs, 'Validation',val_labels)
        settings=control_settings(args,val_labels)
        control_state=checkpoint.get('training_control') if checkpoint else None
        if control_state:
            saved=dict(control_state['settings'])
            for key,flag in {'scheduler':'scheduler','scheduler_patience':'scheduler-patience','factor':'scheduler-factor',
                             'cooldown':'scheduler-cooldown','min_lr':'min-lr','min_delta':'min-delta','patience':'patience','grace':'lr-grace'}.items():
                if '--'+flag in explicit:saved[key]=settings[key]
            if '--monitor' in explicit and saved['monitor']!=settings['monitor']:
                raise ValueError('Resume cannot change the monitored metric')
            settings=saved
        elif checkpoint:
            old=checkpoint.get('early_stopping',{})
            control_state=dict(best=old.get('best',checkpoint.get('best_dice')),bad_checks=old.get('bad_epochs',0))
        if settings['monitor']=='dice' and not val_labels:raise ValueError('Dice monitoring needs validation labels')
        config.update(controls=settings,validation_labels=val_labels,training_labels=train_labels)
        config.setdefault('experiment',experiment_metadata(args))
        set_run_context(model_name,config['variant'],config['experiment'])
        start=checkpoint['epoch']+1 if checkpoint else 0
        config['training_arguments'] = vars(args)
        atomic_json(output/'config.json', config)
        for name, pairs in (('train_pairs',train_pairs),('val_pairs',val_pairs)):
            atomic_json(output/(name+'.json'), pairs)
        training = RegistrationPairs(args, train_pairs, config,require_labels=train_labels)
        validation = RegistrationPairs(val_args, val_pairs, config,require_labels=val_labels)
        generator = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(training, batch_size=config['batch_size'], shuffle=True, generator=generator,
                                  num_workers=args.workers, pin_memory=device.type=='cuda')
        val_loader = DataLoader(validation, batch_size=1, shuffle=False, num_workers=args.workers)
        model = make_model(config, device)
        optimizer = make_optimizer(model, config)
        if checkpoint:
            load_model_state(model, checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            for state in optimizer.state.values():
                for key, value in state.items():
                    if torch.is_tensor(value) and key != 'step': state[key] = value.to(device)
            generator.set_state(checkpoint['generator_state'])
            torch.set_rng_state(checkpoint['torch_rng'])
            if device.type=='cuda' and len(checkpoint.get('cuda_rng', []))==torch.cuda.device_count():
                torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
            if 'python_rng' in checkpoint: random.setstate(checkpoint['python_rng'])
            if 'numpy_rng' in checkpoint:
                state=checkpoint['numpy_rng']
                np.random.set_state((state[0], np.asarray(state[1],dtype=np.uint32), state[2],state[3],state[4]))
        control=TrainingControl(optimizer,settings,control_state)
        if checkpoint and (start>=args.epochs or control.stopped):
            if not (output/'best.pt').is_file():raise FileNotFoundError('Completed run has no selected best.pt')
            # Rewritten so runs finished under older code get the current training_result.json keys.
            write_training_result(output,model_name,start,control,settings)
            log_message(f'Training already complete at epoch {start}; checkpoint {output/"best.pt"}')
            return output/'best.pt'
        efficiency = model_information(model, config, device)
        measured_epochs = []
        if (output/'efficiency.json').is_file():
            previous = json.loads((output/'efficiency.json').read_text())
            measured_epochs = [row for row in previous.get('epochs', []) if row['epoch'] <= start]
            efficiency['previous_execution'] = {key: previous.get(key) for key in ('device','gpu_name','torch_version')}
        efficiency['epochs'] = measured_epochs
        save_efficiency(output, efficiency, measured_epochs, 'efficiency_epochs.csv')
        print('\n'+format_table('BASELINE | TRAINING', [
            ('Model',model_name), ('Variant',config['variant']), ('Epochs',f'{start+1} through {args.epochs}'), ('Device',device),
            ('Precision','float32'), ('Parameters',efficiency['parameters_total']), ('Pairs',f'{len(training)} train / {len(validation)} validation'),
            ('Grid',config['padded_shape']), ('Prealignment',config['prealign']), ('Normalization',config['normalization']),
            ('Similarity',f"{config['sim_loss']} (weight {config['sim_weight']})"), ('Dice weight',config['dice_weight']), ('Learning rate',optimizer.param_groups[0]['lr']),
            ('Early stopping',f'{settings["patience"]} validation checks; min delta {settings["min_delta"]}'),
            ('Scheduler',settings), ('Train / val labels',f'{train_labels} / {val_labels}'),
            ('Training images',str(Path(args.root_dir)/args.images_dir)),
            ('Validation images',str(Path(args.root_dir)/val_args.images_dir)), ('Output',output)
        ]), flush=True)
        history = output/'history.csv'
        keys = ['loss','similarity','regularization','cycle','identity','dice_loss']
        columns = ['epoch',*keys,'validation_dice','validation_loss','validation_nonpositive_jacobian','validation_cell_fold_fraction',
                   'validation_cell_fold_fraction_brain','validation_log_jacobian_std_positive_brain',
                   'best_metric','bad_validations','epoch_seconds','training_seconds','validation_seconds','lr']
        old_rows=[]
        if history.exists():
            with history.open() as handle:
                old_rows=[row for row in csv.DictReader(handle) if int(row['epoch']) <= start]
        history_temporary=history.with_suffix('.csv.tmp')
        with history_temporary.open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=columns,extrasaction='ignore')
            writer.writeheader()
            writer.writerows(old_rows)
        history_temporary.replace(history)
        def save(name, epoch):
            numpy_state=np.random.get_state()
            payload=dict(format_version=3, state_dict=model.state_dict(), optimizer=optimizer.state_dict(), config=config,
                         epoch=epoch, best_dice=control.best if settings['monitor']=='dice' else None, training_control=control.state_dict(),
                         scheduler=control.scheduler.state_dict() if control.scheduler else None,
                         generator_state=generator.get_state(), torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                         python_rng=random.getstate(), numpy_rng=(numpy_state[0],numpy_state[1].tolist(),*numpy_state[2:]))
            temporary=output/(name+'.tmp')
            torch.save(payload,temporary)
            temporary.replace(output/name)
            log_message(f'Checkpoint saved: {output/name} (epoch {epoch+1})')
        with history.open('a',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=columns)
            for epoch in range(start,args.epochs):
                started=time.perf_counter()
                model.train()
                optimizer.zero_grad(set_to_none=True)
                reset_memory(device)
                train_started=time.perf_counter()
                training_compute=None
                validation_compute=None
                totals={key:0. for key in keys}
                count=0
                with BatchProgress('Training',len(train_loader),epoch+1,args.epochs,enabled=args.progress) as progress:
                    for sample in train_loader:
                        moving,fixed=sample['moving'].to(device),sample['fixed'].to(device)
                        optimizer.zero_grad(set_to_none=True)
                        with MacCounter(args.profile_macs and count == 0 and epoch == start) as counter:
                            terms=training_terms(model,moving,fixed,sample,config)
                            if not torch.isfinite(terms['loss']): raise FloatingPointError('Nonfinite training loss')
                            terms['loss'].backward()
                            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                                raise FloatingPointError('Nonfinite model gradients')
                        if args.profile_macs and count == 0 and epoch == start:
                            training_compute=dict(**counter.result, batch_size=int(moving.shape[0]), scope='First training batch: forward, losses and backward; optimizer excluded')
                        optimizer.step()
                        size=moving.shape[0]
                        count+=size
                        for key in keys: totals[key]+=float(terms[key].detach())*size if key in terms else 0.
                        progress.update(loss=f'{totals["loss"]/count:.6f}')
                        del terms, moving, fixed
                train_memory=memory_stats(device)
                synchronize(device)
                train_seconds=time.perf_counter()-train_started
                optimizer.zero_grad(set_to_none=True)
                validation_memory=dict(peak_allocated_gib=None, peak_reserved_gib=None)
                dice=None
                validation_loss=None
                event={'improved':False}
                folding={'nonpositive_jacobian':[],'cell_fold_fraction':[],'cell_fold_fraction_brain':[],'log_jacobian_std_positive_brain':[]}
                validation_seconds=None
                if (epoch+1)%args.val_every==0 or epoch+1==args.epochs:
                    model.eval()
                    reset_memory(device)
                    validation_started=time.perf_counter()
                    scores=[]
                    image_losses=[]
                    with torch.no_grad(), BatchProgress('Validation',len(val_loader),epoch+1,args.epochs,enabled=args.progress) as progress:
                        for sample in val_loader:
                            with MacCounter(args.profile_macs and not image_losses and 'inference_compute' not in efficiency) as counter:
                                warped,flow=predict(model,sample['moving'].to(device),sample['fixed'].to(device),config)
                            if args.profile_macs and not image_losses and 'inference_compute' not in efficiency:
                                validation_compute=dict(**counter.result, batch_size=1, scope='One eval prediction; all Bayes MC samples included')
                            row=validation_registration_scores(validation,int(sample['index'][0]),flow[0],cell_metrics=False)
                            if row['dice'] is not None: scores.append(row['dice'])
                            for key in folding:
                                if row.get(key) is not None: folding[key].append(row[key])
                            image_losses.append(float(image_similarity(warped,sample['fixed'].to(device),config,sample_masks(sample,device).get('fixed'))))
                            progress.update(Dice=f'{np.mean(scores):.5f}' if scores else 'n/a',loss=f'{np.mean(image_losses):.6f}')
                            del warped, flow
                    validation_memory=memory_stats(device)
                    validation_seconds=time.perf_counter()-validation_started
                    dice=float(np.mean(scores)) if scores else None
                    validation_loss=float(np.mean(image_losses))
                    event=control.update(dice if settings['monitor']=='dice' else validation_loss)
                    if event['lr_reduced']:
                        monitored=dice if settings['monitor']=='dice' else validation_loss
                        log_message(f'Learning rate reduced: {event["old_lr"]} -> {event["new_lr"]}; validation {settings["monitor"]}={monitored:.6f}')
                    if event['improved']:save('best.pt',epoch)
                save('last.pt',epoch)
                efficiency_row=dict(epoch=epoch+1, batch_size=config['batch_size'], train_seconds=train_seconds,
                                    gpu_name=efficiency['gpu_name'], device=str(device),
                                    train_peak_allocated_gib=train_memory['peak_allocated_gib'], train_peak_reserved_gib=train_memory['peak_reserved_gib'],
                                    validation_peak_allocated_gib=validation_memory['peak_allocated_gib'], validation_peak_reserved_gib=validation_memory['peak_reserved_gib'])
                measured_epochs.append(efficiency_row)
                if training_compute is not None: efficiency['training_compute']=training_compute
                if validation_compute is not None: efficiency['inference_compute']=validation_compute
                efficiency['epochs']=measured_epochs
                efficiency['total_measured_training_seconds']=sum(r.get('train_seconds',0) for r in measured_epochs)
                for metric in ('train_peak_allocated_gib','train_peak_reserved_gib','validation_peak_allocated_gib','validation_peak_reserved_gib'):
                    efficiency[metric]=max((row[metric] for row in measured_epochs if row.get(metric) is not None),default=None)
                efficiency['memory_scope_training']='Peak over training batches including parameters, buffers, optimizer state, gradients, activations and label loss; validation recorded separately'
                save_efficiency(output, efficiency, measured_epochs, 'efficiency_epochs.csv')
                row=dict(epoch=epoch+1,**{key:totals[key]/count for key in keys},validation_dice=dice,
                         validation_loss=validation_loss,**{'validation_'+key:float(np.mean(v)) if v else None for key,v in folding.items()},best_metric=control.best,bad_validations=control.bad_checks,epoch_seconds=time.perf_counter()-started,
                         training_seconds=train_seconds,validation_seconds=validation_seconds,lr=optimizer.param_groups[0]['lr'])
                writer.writerow(row)
                handle.flush()
                validated=validation_seconds is not None
                validation_values=dict(dice=dice,**{key:row['validation_'+key] for key in folding})
                metric_rows=[('Pairs',str(count),str(len(val_loader)) if validated else 'not run'),
                             metric_row('Total loss',row['loss'],None)]
                for key,name in (('similarity','sim'),('regularization','regularization'),('cycle','cycle'),('identity','identity'),('dice_loss','dice')):
                    # validation measures the image similarity only
                    metric_rows.append(metric_row('Loss '+name,row[key],validation_loss if key=='similarity' else None))
                metric_rows.extend(validation_metric_rows(validation_values))
                print_epoch_report(epoch+1,args.epochs,row['lr'],train_seconds,validation_seconds,
                                   (train_memory['peak_allocated_gib'],validation_memory['peak_allocated_gib']),metric_rows,
                                   selection_status_rows(control,validated,event['improved']))
                if control.stopped:
                    log_message(f'Early stopping: {control.bad_checks} validation checks without {settings["monitor"]} improvement; {control.since_lr} checks since LR reduction')
                    break
        write_training_result(output,model_name,epoch+1,control,settings)
        print(f'Best checkpoint: {output/"best.pt"}',flush=True)
        return output/'best.pt'
