import argparse
import json
from pathlib import Path
from tempfile import mkdtemp


def reevaluate_pair(root, index, pair, config, cell_metrics=None, label_ids=None, absent_labels='keep'):
    import nibabel as nib
    import numpy as np
    from evaluation_metrics import (additional_pair_scores, deformation_scores, dice_scores, jacobian_numpy,
                                    cell_deformation_scores, skipped_labels)

    work = root / f'pair_{index:05d}' / 'moving_to_fixed'
    row = json.loads((work / 'metrics.json').read_text())
    if row['fixed'] != pair['fixed'] or row['moving'] != pair['moving']:
        raise ValueError('Saved metric pair identity does not match the manifest')
    fixed = nib.load(str(work / 'fixed.nii.gz'))
    if len(fixed.shape) != 3:
        raise ValueError('Expected a 3D fixed image')

    def load_fixed_grid(filename, vector=False):
        image = nib.load(str(work / filename))
        shape = (*fixed.shape, 1, 3) if vector else fixed.shape
        if image.shape != shape or not np.allclose(image.affine, fixed.affine):
            raise ValueError(f'{filename} is not on the saved fixed grid')
        if image.header.get_xyzt_units()[0] != fixed.header.get_xyzt_units()[0]:
            raise ValueError(f'{filename} has different spatial units from the saved fixed image')
        values = image.get_fdata(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f'{filename} contains nonfinite values')
        return values

    ras = load_fixed_grid('displacement.nii.gz', vector=True)[..., 0, :]
    voxel = np.einsum('ab,ijkb->aijk', np.linalg.inv(fixed.affine[:3, :3]), ras).astype(np.float32)
    brain_mask = load_fixed_grid('fixed_mask.nii.gz') > 0
    row.update(deformation_scores(jacobian_numpy(voxel), brain_mask))
    compute_cells = config.get('cell_metrics', False) if cell_metrics is None else cell_metrics
    if compute_cells:
        row.update(cell_deformation_scores(voxel, brain_mask))
    else:
        for key in ('cell_fold_fraction', 'cell_fold_fraction_brain', 'cell_jacobian_min', 'tetrahedron_nonpositive_fraction'):
            row.pop(key, None)
    del ras, voxel
    target, prediction, prealigned_labels, table, skip = None, None, None, None, None
    if config['labels_available']:
        prediction = load_fixed_grid('warped_labels.nii.gz')
        target = load_fixed_grid('fixed_labels.nii.gz')
        prealigned_labels = load_fixed_grid('prealigned_moving_labels.nii.gz')
        table = config['preprocessing']['label_ids']
        if label_ids is not None:   # saved indices of the run's table -> indices of label_ids; labels not in it become background
            position = {int(value): i for i, value in enumerate(label_ids)}
            remap = np.asarray([position.get(int(value), 0) for value in table])
            prediction, target, prealigned_labels = (remap[np.rint(x).astype(np.int64)] for x in (prediction, target, prealigned_labels))
            for key in [k for k in row if '_label_' in k and int(k.rsplit('_', 1)[1]) not in position]:
                row.pop(key)
            table = list(label_ids)
        skip = None
        if absent_labels in ('score', 'skip'):   # apply this rule now, from the saved moving and fixed labels
            moving = np.rint(nib.load(str(work / 'moving_labels.nii.gz')).get_fdata()).astype(np.int64)
            if label_ids is not None:
                moving = remap[moving]
            skip = skipped_labels(moving, target, len(table), absent_labels)
            row.pop('absent_labels', None)
            row.pop('labels_skipped', None)
            if skip is not None:
                row['absent_labels'] = 'skip'
                row['labels_skipped'] = ' '.join(str(label) for label, flag in zip(table, skip) if flag)
        # Otherwise labels the original evaluation skipped under the dataset's absent_labels rule stay skipped.
        elif row.get('absent_labels') == 'skip':
            skipped = {int(label) for label in (row.get('labels_skipped') or '').split()}
            skip = np.asarray([label in skipped for label in table])
        row['dice'], scores = dice_scores(prediction, target, len(table), skip)
        row['prealigned_dice'], _ = dice_scores(prealigned_labels, target, len(table), skip)
        for label, score in zip(table[1:], scores):
            row[f'dice_label_{label}'] = float(score) if np.isfinite(score) else None
    row.update(additional_pair_scores(
        load_fixed_grid('warped_image.nii.gz'), fixed.get_fdata(dtype=np.float32),
        load_fixed_grid('prealigned_moving.nii.gz'), brain_mask, fixed.affine,
        fixed.header.get_xyzt_units()[0], label_ids=table, warped_labels=prediction,
        fixed_labels=target, prealigned_labels=prealigned_labels, skip=skip,
    ))
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description='Recompute Dice, folding, HD95, ASSD, SSIM, PSNR, MAE and RMSE from saved VoteMorph inference outputs on CPU')
    parser.add_argument('--inference-dir', required=True, help='One completed inference run containing run_config.json, pairs.json and pair_* folders')
    parser.add_argument('--output-dir', help='New or empty destination; default: a new run under INFERENCE_DIR/reevaluation')
    parser.add_argument('--cell-metrics', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--progress', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--label-ids-json', help='Score against this label table instead of the run\'s; saved labels it lacks become background')
    parser.add_argument('--absent-labels', choices=('keep', 'score', 'skip'), default='keep',
                        help='keep the run\'s rule, or apply score/skip (labels absent from either input left out)')
    args = parser.parse_args(argv)
    label_ids = json.loads(Path(args.label_ids_json).read_text()) if args.label_ids_json else None
    from console_reporting import BatchProgress, format_table, set_run_context
    from evaluation import write_results
    from evaluation_metrics import additional_metrics_protocol

    root = Path(args.inference_dir).expanduser().resolve()
    config = json.loads((root / 'run_config.json').read_text())
    set_run_context('VoteMorph',config['model']['model'],config.get('experiment',{}))
    expected = json.loads((root / 'pairs.json').read_text())
    if not isinstance(expected, list) or not expected:
        raise ValueError('pairs.json must contain a nonempty list of registration pairs')
    if args.output_dir:
        evaluation_dir = Path(args.output_dir).expanduser().resolve()
        if evaluation_dir.exists() and (not evaluation_dir.is_dir() or any(evaluation_dir.iterdir())):
            raise FileExistsError(f'Evaluation output must be a new or empty directory: {evaluation_dir}')
        evaluation_dir.mkdir(parents=True, exist_ok=True)
    else:
        parent = root / 'reevaluation'
        parent.mkdir(exist_ok=True)
        evaluation_dir = Path(mkdtemp(prefix='run_', dir=parent))
    evaluation_config = {
        'inference_dir': str(root), 'model': config['model']['model'], 'pairs': len(expected),
        'labels_available': config['labels_available'], 'device': 'cpu',
        'cell_metrics': config.get('cell_metrics', False) if args.cell_metrics is None else args.cell_metrics,
        'additional_metrics': additional_metrics_protocol(),
        'existing_mse_ncc': 'Retained from original metrics.json; these used network-normalized input images',
        'label_ids': label_ids or config.get('preprocessing', {}).get('label_ids'), 'absent_labels': args.absent_labels,
    }
    context = config if label_ids is None else {**config, 'preprocessing': {**config['preprocessing'], 'label_ids': label_ids}}
    (evaluation_dir / 'evaluation_config.json').write_text(json.dumps(evaluation_config, indent=2, allow_nan=False))
    (evaluation_dir / 'pairs.json').write_text(json.dumps(expected, indent=2, allow_nan=False))
    print('\n' + format_table('VOTEMORPH | SAVED-OUTPUT EVALUATION', [
        ('Model', config['model']['model']), ('Pairs', len(expected)),
        ('Labels', 'Available' if config['labels_available'] else 'Unavailable; image and deformation metrics only'),
        ('Computation', 'CPU; no model loading or registration'),
        ('Source', str(root)), ('Output', str(evaluation_dir)),
        ('New metrics', 'HD95, ASSD, SSIM, PSNR, MAE, RMSE; final and prealigned'),
    ]), flush=True)
    rows = []
    with BatchProgress('Saved-output evaluation', len(expected), enabled=args.progress, unit='pairs') as progress:
        for index, pair in enumerate(expected):
            try:
                row = reevaluate_pair(root, index, pair, config, args.cell_metrics, label_ids, args.absent_labels)
            except Exception as error:
                raise RuntimeError(f'Evaluation failed for pair {index}: {pair}. Source: {root / f"pair_{index:05d}"}') from error
            rows.append(row)
            destination = evaluation_dir / f'pair_{index:05d}' / 'moving_to_fixed'
            destination.mkdir(parents=True)
            (destination / 'metrics.json').write_text(json.dumps(row, indent=2, allow_nan=False))
            progress.update(Dice=row.get('dice'), HD95=row.get('hd95'), SSIM=row.get('ssim'))
    summary = write_results(rows, evaluation_dir, config['model']['model'],context=context)
    summary['source_inference_dir'] = str(root)
    summary['labels_available'] = config['labels_available']

    print(f'\nEvaluation results: {evaluation_dir}', flush=True)
    return evaluation_dir


if __name__ == '__main__':
    main()
