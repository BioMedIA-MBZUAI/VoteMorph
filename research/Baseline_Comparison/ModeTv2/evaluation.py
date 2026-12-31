import csv
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from evaluation_metrics import (absent_label_rule, deformation_scores, dice_scores, image_scores, jacobian_numpy, warp_numpy,
                                cell_deformation_scores, skipped_labels)


def label_skip(dataset, native):
    """Classes this pair leaves out of the label scores under the dataset's absent_labels rule (None: score all)."""
    args = getattr(dataset, 'args', None)
    rule = absent_label_rule(args.root_dir, getattr(args, 'dataset_json', 'dataset.json')) if args is not None else 'score'
    return skipped_labels(native['moving_labels'], native['fixed_labels'], len(dataset.preprocessing['label_ids']), rule)


def save_vector(array, reference, path):
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    header.set_slope_inter(1, 0)
    header.set_intent('vector')
    nib.save(nib.Nifti1Image(np.asarray(array, dtype=np.float32)[..., None, :], reference.affine, header), str(path))


def validation_registration_scores(dataset, index, flow, cell_metrics=False):
    # A torch field is scored with torch on its own device (the GPU during training); a numpy field on the CPU.
    if not isinstance(flow, np.ndarray):
        return _validation_scores_torch(dataset, index, flow, cell_metrics)
    native = dataset.native_pair(index)
    if dataset.rigid_paths[index] is None:
        prediction = warp_numpy(native['moving_labels'], flow, order=0) if dataset.require_labels else None
        composite = flow
    else:
        reference = dataset.references[dataset.pairs[index]['fixed']]
        with TemporaryDirectory(prefix='votemorph_validation_') as temporary:
            _, prediction, physical, _ = _ants_outputs(dataset, index, native, flow, Path(temporary))
        composite = np.einsum('ab,ijkb->aijk', np.linalg.inv(reference.affine[:3, :3]), physical).astype(np.float32)
    dice = None
    if dataset.require_labels:
        dice, _ = dice_scores(prediction, native['fixed_labels'], len(dataset.preprocessing['label_ids']), label_skip(dataset, native))
        if dice is None:
            raise ValueError('Validation pair contains no foreground segmentation labels')
    result = {'dice': dice, **deformation_scores(jacobian_numpy(composite), native['fixed_mask'])}
    if cell_metrics:
        result.update(cell_deformation_scores(composite, native['fixed_mask']))
    return result


def _validation_scores_torch(dataset, index, flow, cell_metrics):
    import torch
    from evaluation_metrics import (cell_deformation_scores_torch, deformation_scores_torch, dice_scores_torch,
                                    jacobian_torch, warp_labels_torch)
    native = dataset.native_pair(index)
    device = flow.device
    flow = flow.detach().float()
    def upload(array, dtype=np.float32):
        return torch.from_numpy(np.ascontiguousarray(array, dtype=dtype)).to(device)
    if dataset.rigid_paths[index] is None:
        prediction = warp_labels_torch(upload(native['moving_labels']), flow) if dataset.require_labels else None
        composite = flow
    else:
        reference = dataset.references[dataset.pairs[index]['fixed']]
        with TemporaryDirectory(prefix='votemorph_validation_') as temporary:
            _, prediction, physical, _ = _ants_outputs(dataset, index, native, flow.cpu().numpy(), Path(temporary))
        composite = upload(np.einsum('ab,ijkb->aijk', np.linalg.inv(reference.affine[:3, :3]), physical))
        prediction = upload(prediction) if prediction is not None else None
    dice = None
    if dataset.require_labels:
        dice, _ = dice_scores_torch(prediction, upload(native['fixed_labels']), len(dataset.preprocessing['label_ids']),
                                    label_skip(dataset, native))
        if dice is None:
            raise ValueError('Validation pair contains no foreground segmentation labels')
    mask = upload(native['fixed_mask'], bool)
    result = {'dice': dice, **deformation_scores_torch(jacobian_torch(composite), mask)}
    if cell_metrics:
        result.update(cell_deformation_scores_torch(composite, mask))
    return result


def _ants_outputs(dataset, index, native, flow, work):
    from registration_data import ants_module, as_ants
    ants = ants_module()
    pair = dataset.pairs[index]
    fixed_meta, moving_meta = dataset.references[pair['fixed']], dataset.references[pair['moving']]
    fixed = as_ants(native['fixed'], fixed_meta)
    moving = as_ants(native['moving'], moving_meta)
    ras_to_lps = np.diag([-1.0, -1.0, 1.0])
    physical_lps = np.einsum('ab,bijk->ijka', ras_to_lps @ fixed_meta.affine[:3, :3], flow).astype(np.float32)
    learned_path = work / 'ants_learned_warp.nii.gz'
    rigid_path = work / 'rigid_transform.mat'
    ants.image_write(as_ants(physical_lps, fixed_meta), str(learned_path))
    shutil.copyfile(dataset.rigid_paths[index], rigid_path)
    transforms = [str(learned_path), str(rigid_path)]
    options = dict(fixed=fixed, transformlist=transforms, whichtoinvert=[False, False], singleprecision=True)
    warped_image = ants.apply_transforms(moving=moving, interpolator='linear', **options).numpy()
    warped_labels = None
    if dataset.require_labels:
        warped_labels = ants.apply_transforms(moving=as_ants(native['moving_labels'], moving_meta),
                                              interpolator='nearestNeighbor', **options).numpy()
    composed = ants.apply_transforms(moving=moving, compose=str(work / 'ants_composed_'), **options)
    if composed is None or not Path(composed).is_file():
        raise RuntimeError('ANTs did not produce a composed transformation')
    composite_path = work / 'ants_composite_warp.nii.gz'
    shutil.move(composed, composite_path)
    composite_lps = ants.image_read(str(composite_path)).numpy()
    physical_ras = np.einsum('ab,ijkb->ijka', ras_to_lps, composite_lps).astype(np.float32)
    return warped_image, warped_labels, physical_ras, [Path(path).name for path in transforms]


def evaluate_pair(dataset, index, flow, work_dir, registration_seconds=None, peak_memory_gib=None, cell_metrics=False):
    from registration_data import save_volume
    from evaluation_metrics import additional_pair_scores, additional_metrics_protocol
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    pair = dataset.pairs[index]
    native = dataset.native_pair(index)
    sample = dataset[index]
    reference = dataset.references[pair['fixed']]
    if flow.shape != (3, *reference.shape) or not np.isfinite(flow).all():
        raise ValueError('Invalid full-volume network displacement')
    if dataset.rigid_paths[index] is None:
        warped_image = warp_numpy(native['moving'], flow)
        warped_labels = warp_numpy(native['moving_labels'], flow, order=0) if dataset.require_labels else None
        physical_ras = np.einsum('ab,bijk->ijka', reference.affine[:3, :3], flow).astype(np.float32)
        transform_files = []
    else:
        warped_image, warped_labels, physical_ras, transform_files = _ants_outputs(dataset, index, native, flow, work)
    composite_voxel = np.einsum('ab,ijkb->aijk', np.linalg.inv(reference.affine[:3, :3]), physical_ras).astype(np.float32)
    jacobian = jacobian_numpy(composite_voxel)
    metrics = {
        'pair_index': index, 'fixed': pair['fixed'], 'moving': pair['moving'],
        'direction': 'moving_to_fixed', 'dice': None, 'prealigned_dice': None,
        'registration_seconds': registration_seconds, 'peak_cuda_memory_gib': peak_memory_gib,
        **deformation_scores(jacobian, native['fixed_mask']),
    }
    if cell_metrics:
        metrics.update(cell_deformation_scores(composite_voxel, native['fixed_mask']))
    normalized_warp = warp_numpy(sample['moving'][0].numpy(), flow, mode='nearest')
    metrics.update(image_scores(normalized_warp, sample['fixed'][0].numpy(), native['fixed_mask']))
    skip = label_skip(dataset, native) if dataset.require_labels else None
    if dataset.require_labels:
        metrics['dice'], per_label = dice_scores(warped_labels, native['fixed_labels'], len(dataset.preprocessing['label_ids']), skip)
        metrics['prealigned_dice'], _ = dice_scores(sample['moving_labels'][0].numpy(), native['fixed_labels'],
                                                     len(dataset.preprocessing['label_ids']), skip)
        if skip is not None:
            metrics['absent_labels'] = 'skip'
            metrics['labels_skipped'] = ' '.join(str(label_id) for label_id, flag in zip(dataset.preprocessing['label_ids'], skip) if flag)
        for label_id, score in zip(dataset.preprocessing['label_ids'][1:], per_label):
            metrics[f'dice_label_{label_id}'] = float(score) if np.isfinite(score) else None
        remap = np.asarray(dataset.preprocessing['label_ids'], dtype=np.int32)
        save_volume(native['fixed_labels'], reference, work / 'fixed_labels.nii.gz', np.int16)
        save_volume(native['moving_labels'], dataset.references[pair['moving']], work / 'moving_labels.nii.gz', np.int16)
        save_volume(sample['moving_labels'][0].numpy(), reference, work / 'prealigned_moving_labels.nii.gz', np.int16)
        save_volume(warped_labels, reference, work / 'warped_labels.nii.gz', np.int16)
        save_volume(remap[np.rint(warped_labels).astype(np.int64)], reference, work / 'warped_labels_original_ids.nii.gz', np.int32)
    save_volume(native['fixed'], reference, work / 'fixed.nii.gz')
    save_volume(native['moving'], dataset.references[pair['moving']], work / 'moving.nii.gz')
    prealigned = (np.load(dataset.cache_paths[index] / 'moving.npy', allow_pickle=False)
                  if dataset.cache_paths[index] is not None else native['moving'])
    metrics.update(additional_pair_scores(
        warped_image, native['fixed'], prealigned, native['fixed_mask'], reference.affine,
        reference.header.get_xyzt_units()[0],
        label_ids=dataset.preprocessing['label_ids'] if dataset.require_labels else None,
        warped_labels=warped_labels,
        fixed_labels=native['fixed_labels'] if dataset.require_labels else None,
        prealigned_labels=sample['moving_labels'][0].numpy() if dataset.require_labels else None,
        skip=skip,
    ))
    save_volume(prealigned, reference, work / 'prealigned_moving.nii.gz')
    save_volume(native['fixed_mask'], reference, work / 'fixed_mask.nii.gz', np.uint8)
    save_volume(warped_image, reference, work / 'warped_image.nii.gz')
    save_volume(jacobian, reference, work / 'jacobian.nii.gz')
    save_vector(physical_ras, reference, work / 'displacement.nii.gz')
    save_vector(np.moveaxis(flow, 0, -1), reference, work / 'learned_displacement_voxel.nii.gz')
    (work / 'transforms.json').write_text(json.dumps({
        'pair': pair, 'direction': 'moving_to_fixed', 'prealignment': dataset.preprocessing['prealign'],
        'ants_forward_transforms': transform_files,
        'sampling_equation': 'warped_fixed_grid(x) = moving_original(phi(x))',
        'displacement.nii.gz': 'Composite fixed-domain pull displacement in physical RAS components; shape I,J,K,1,3',
        'learned_displacement_voxel.nii.gz': 'Residual pull displacement in fixed voxel axes (i,j,k), voxel units; shape I,J,K,1,3',
        'ants_files': 'ANTs-native transform files; use these with ants.apply_transforms for rigid+learned replay',
        'label_values': 'Consecutive indices into label_ids; original IDs are also exported',
        'label_ids': dataset.preprocessing['label_ids'],
        'spatial_units': reference.header.get_xyzt_units()[0],
        'jacobian': 'Central finite differences, one-sided at boundaries, on the unmasked composite field',
        'cell_metric': 'Six oriented tetrahedra per voxel cell, fixed 000-to-111 triangulation; this is not the ten-stencil digital-diffeomorphism criterion',
        'metrics_region': 'Dice over the full fixed grid; NCC/MSE in the fixed brain mask; folding over full grid and brain ROI',
        'additional_metrics': additional_metrics_protocol(),
    }, indent=2, allow_nan=False))
    (work / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
    return metrics


def write_results(rows, output_dir, model_name, context=None, efficiency=None):
    from result_schema import filenames, identity, build_summary, atomic_json
    context = context or (json.loads((Path(output_dir)/'run_config.json').read_text()) if (Path(output_dir)/'run_config.json').is_file() else {})
    if efficiency is None and (Path(output_dir)/'efficiency.json').is_file():
        efficiency=json.loads((Path(output_dir)/'efficiency.json').read_text())
    summary_name,csv_name=filenames(context,model_name)
    model_identity,variant=identity(context,model_name)
    for row in rows:
        row.update(model=model_identity,variant=variant,experiment_id=context.get('experiment',{}).get('id'))
        case=Path(output_dir)/f'pair_{int(row["pair_index"]):05d}'/'moving_to_fixed'/'metrics.json'
        if case.parent.is_dir():atomic_json(case,row)
    output = Path(output_dir)
    if not rows:
        raise ValueError('No evaluation results')
    output.mkdir(parents=True, exist_ok=True)
    metadata_keys = ('additional_metrics_version', 'image_metric_inputs', 'surface_distance_units', 'absent_labels')
    metadata = {}
    for key in metadata_keys:
        values = list(dict.fromkeys(row[key] for row in rows if row.get(key) is not None))
        if len(values) > 1:
            raise ValueError(f'Cannot pool different {key}: {values}')
        if values:
            metadata[key] = values[0]
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / csv_name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    summary = {'model': model_name, 'pairs': len(rows), 'std_definition': 'population standard deviation across pairs'}
    summary.update(metadata)
    for key in columns:
        if key in ('pair_index','fixed','moving','direction','model','variant','experiment_id','timing_scope','brain_jacobian_status','labels_skipped', *metadata_keys):
            continue
        values = [row[key] for row in rows if row.get(key) is not None]
        if values and all(isinstance(value, (float, int)) or value in ('+inf', '-inf') for value in values):
            numeric = np.asarray(values, dtype=np.float64)
            finite = numeric[np.isfinite(numeric)]
            positive, negative = int(np.isposinf(numeric).sum()), int(np.isneginf(numeric).sum())
            if positive or negative:
                summary[key + '_mean'] = None if positive and negative else ('+inf' if positive else '-inf')
                summary[key + '_std'] = None
            else:
                summary[key + '_mean'] = float(np.mean(numeric))
                summary[key + '_std'] = float(np.std(numeric))
            summary[key + '_finite_count'] = int(finite.size)
            summary[key + '_positive_infinite_count'] = positive
            summary[key + '_negative_infinite_count'] = negative
            if positive or negative:
                summary[key + '_finite_mean'] = float(finite.mean()) if finite.size else None
                summary[key + '_finite_std'] = float(finite.std()) if finite.size else None
        else:
            summary[key + '_mean'] = None
            summary[key + '_std'] = None
        summary[key + '_count'] = len(values)
        summary[key + '_missing_count'] = len(rows) - len(values)
    atomic_json(output / summary_name, build_summary(summary,context,efficiency,output,csv_name))
    if 'additional_metrics_version' in metadata:
        from evaluation_metrics import additional_metrics_protocol
        (output / 'metric_definitions.json').write_text(json.dumps(additional_metrics_protocol(), indent=2, allow_nan=False))
        table = additional_results_table(summary)
        (output / 'additional_metrics.txt').write_text(table + '\n')
        print('\n' + table, flush=True)
    return summary


def additional_results_table(summary):
    from console_reporting import format_table

    def value(key):
        mean, std = summary.get(key + '_mean'), summary.get(key + '_std')
        mean_text = f'{mean:.5f}' if isinstance(mean, (float, int)) else str(mean or 'N/A')
        std_text = f' +/- {std:.5f}' if isinstance(std, (float, int)) else ''
        return f'{mean_text}{std_text} (n={summary.get(key + "_count", 0)})'

    units = summary.get('surface_distance_units') or 'unavailable'
    rows = [('Pairs', summary['pairs']), ('Surface units', units), ('Values', 'Mean +/- population SD across pairs')]
    for key, label in (('dice', 'Dice'), ('hd95', 'HD95'), ('assd', 'ASSD'), ('ssim', 'SSIM'),
                       ('psnr', 'PSNR (dB)'), ('nonpositive_jacobian_brain', 'Nonpositive J brain (fraction)'),
                       ('log_jacobian_std_positive', 'SDlogJ positive'), ('log_jacobian_std_positive_brain', 'SDlogJ positive brain'), ('mae_raw', 'MAE (native)'), ('rmse_raw', 'RMSE (native)')):
        if key + '_mean' in summary:
            rows.append((label, value(key)))
        if 'prealigned_' + key + '_mean' in summary:
            rows.append(('Prealigned ' + label, value('prealigned_' + key)))
    rows.append(('Infinite distances', 'A foreground label is absent in only one segmentation'))
    rows.append(('Infinite PSNR', 'Zero image error with a positive fixed intensity range'))
    return format_table(summary['model'] + ' | EVALUATION METRICS', rows)
