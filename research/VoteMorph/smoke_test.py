import argparse
import csv
import gc
import json
import math
import sys
from dataclasses import fields
from pathlib import Path
from tempfile import mkdtemp

from configuration_data import LossConfig, MODEL_NAMES, ModelConfig
from votemorph_cli import add_data_arguments, add_dataclass_arguments, add_progress_arguments
from pair_selection import check_disjoint, check_pair_files, evaluation_directories, select_pairs, validation_directories


def _options(args, cls, skip=()):
    result = []
    for field in fields(cls):
        if field.name in skip:
            continue
        value = getattr(args, field.name)
        name = field.name.replace('_', '-')
        if isinstance(value, bool):
            result.append('--' + ('' if value else 'no-') + name)
        else:
            result.extend(['--' + name, str(value)])
    return result


def _folders(args):
    return ['--images-dir', args.images_dir, '--masks-dir', args.masks_dir, '--labels-dir', args.labels_dir,
            '--val-images-dir', args.val_images_dir, '--val-masks-dir', args.val_masks_dir,
            '--val-labels-dir', args.val_labels_dir]


def _test_folders(args):
    return ['--test-images-dir', args.test_images_dir, '--test-masks-dir', args.test_masks_dir,
            '--test-labels-dir', args.test_labels_dir]


def _check_outputs(run, output, model_name):
    import nibabel as nib
    import numpy as np
    from evaluate_votemorph import main as reevaluate
    with (run / 'training/history.csv').open(newline='') as handle:
        history = list(csv.DictReader(handle))
    if len(history) != 1 or history[0]['epoch'] != '1':
        raise RuntimeError('Smoke training must complete exactly one epoch')
    for key in ('loss', 'validation_dice', 'validation_nonpositive_jacobian'):
        if not math.isfinite(float(history[0][key])):
            raise RuntimeError(f'Invalid training metric: {key}')
    for checkpoint in ('best.pt', 'last.pt'):
        if not (run / 'training' / checkpoint).is_file():
            raise RuntimeError(f'Missing checkpoint: {checkpoint}')
    from result_schema import read_summary
    summary = read_summary(output)
    if summary['pairs'] != 2:
        raise RuntimeError('Expected exactly two inference pairs')
    for key in ('dice_mean', 'nonpositive_jacobian_mean', 'registration_seconds_mean'):
        if summary.get(key) is None or not math.isfinite(summary[key]):
            raise RuntimeError(f'Invalid inference summary: {key}')
    with next(output.glob('*-cases.csv')).open(newline='') as handle:
        if len(list(csv.DictReader(handle))) != 2:
            raise RuntimeError('Expected exactly two CSV result rows')
    for index in range(2):
        work = output / f'pair_{index:05d}/moving_to_fixed'
        fixed = nib.load(str(work / 'fixed.nii.gz'))
        for name in ('warped_image.nii.gz', 'warped_labels.nii.gz', 'jacobian.nii.gz', 'fixed_mask.nii.gz'):
            image = nib.load(str(work / name))
            if image.shape != fixed.shape or not np.allclose(image.affine, fixed.affine) or not np.isfinite(image.get_fdata()).all():
                raise RuntimeError(f'Invalid NIfTI output: {name}')
        for name in ('displacement.nii.gz', 'learned_displacement_voxel.nii.gz'):
            image = nib.load(str(work / name))
            if image.shape != (*fixed.shape, 1, 3) or not np.allclose(image.affine, fixed.affine) or not np.isfinite(image.get_fdata()).all():
                raise RuntimeError(f'Invalid displacement output: {name}')
        json.loads((work / 'transforms.json').read_text())
    result = reevaluate(['--inference-dir', str(output)])
    repeated = read_summary(result)
    for key in ('dice_mean', 'nonpositive_jacobian_mean'):
        if not math.isclose(summary[key], repeated[key], abs_tol=1e-6):
            raise RuntimeError(f'Saved-output reevaluation changed {key}')
    if 'cell_fold_fraction_mean' in summary:
        if not math.isclose(summary['cell_fold_fraction_mean'], repeated['cell_fold_fraction_mean'], abs_tol=1e-6):
            raise RuntimeError('Saved-output reevaluation changed cell folding')
    return summary


def main(argv=None, default_model=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description='3 training pairs, 2 validation pairs, 1 epoch, checkpoint reload and inference on 2 labeled pairs')
    parser.add_argument('--model', choices=(*MODEL_NAMES, 'all'), default=default_model or 'votemorph_svf')
    add_data_arguments(parser)
    add_progress_arguments(parser)
    add_dataclass_arguments(parser, ModelConfig, skip=('model',))
    add_dataclass_arguments(parser, LossConfig)
    parser.add_argument('--train-pairs-json')
    parser.add_argument('--val-pairs-json')
    parser.add_argument('--eval-pairs-json')
    parser.add_argument('--eval-split', choices=('val', 'test'), default='val')
    parser.add_argument('--train-pair-source', choices=('adjacent', 'registration_train'), default='registration_train')
    parser.add_argument('--prealign', choices=('rigid', 'none', 'deeds_affine', 'deeds_affine_zsearch'), default='rigid')
    parser.add_argument('--normalization', choices=('none', 'minmax', 'robust', 'zscore'), default='none')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', default='experiments/votemorph_smoke')
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--gnn-sweep', action='store_true')
    parser.add_argument('--label-ids-json')
    parser.add_argument('--cell-metrics', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--train-metrics', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--test-images-dir', default='imagesTs')
    parser.add_argument('--test-masks-dir', default='masksTs')
    parser.add_argument('--test-labels-dir', default='labelsTs')
    args = parser.parse_args(arguments)
    if default_model and args.model != default_model:
        parser.error(f'This smoke entry point is for {default_model}')
    import torch
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    session = Path(mkdtemp(prefix='run_', dir=root))
    if args.synthetic:
        from synthetic_data import make_synthetic_dataset
        args.root_dir = str(make_synthetic_dataset(session / 'synthetic_dataset'))
        args.images_dir, args.masks_dir, args.labels_dir = 'imagesTr', 'masksTr', 'labelsTr'
        args.val_images_dir, args.val_masks_dir, args.val_labels_dir = 'imagesVal', 'masksVal', 'labelsVal'
        args.dataset_json = 'dataset.json'
        args.label_ids_json = str(Path(args.root_dir)/'label_ids.json')
        explicit = {value.split('=')[0] for value in arguments if value.startswith('--')}
        defaults = {'feat_ch': 8, 'base_ch': 4, 'depth': 2, 'heads': 2, 'fine_k': 8,
                    'coarse_k': 4, 'finer_k': 4, 'intra_k': 4, 'query_chunk': 64, 'prealign': 'none'}
        for key, value in defaults.items():
            if '--' + key.replace('_', '-') not in explicit:
                setattr(args, key, value)
        if args.eval_split == 'test':
            args.test_images_dir, args.test_masks_dir, args.test_labels_dir = 'imagesTs', 'masksTs', 'labelsTs'
    train_pairs = select_pairs(args, 'train', args.train_pairs_json, limit=3)
    val_pairs = select_pairs(args, 'val', args.val_pairs_json, limit=2)
    eval_pairs = select_pairs(args, args.eval_split, args.eval_pairs_json or (args.val_pairs_json if args.eval_split == 'val' else None), limit=2)
    validation_args = validation_directories(args)
    evaluation_args = evaluation_directories(args, eval_pairs) if args.eval_split == 'test' else validation_args
    for settings, pairs, split in ((args, train_pairs, 'train'), (validation_args, val_pairs, 'val'), (evaluation_args, eval_pairs, args.eval_split)):
        check_pair_files(settings, pairs, split)
    check_disjoint(train_pairs, val_pairs, 'Training/validation')
    check_disjoint(train_pairs, eval_pairs, 'Training/inference')
    if args.eval_split == 'test':
        check_disjoint(val_pairs, eval_pairs, 'Validation/test')
    for name, pairs in (('train', train_pairs), ('val', val_pairs), ('inference', eval_pairs)):
        (session / f'{name}_pairs.json').write_text(json.dumps(pairs, indent=2))
    common = ['--root-dir', args.root_dir, '--dataset-json', args.dataset_json,
              '--cache-dir', args.cache_dir, '--device', args.device, '--workers', str(args.workers),
              '--threads', str(args.threads), '--precision', args.precision]
    selected = MODEL_NAMES if args.model == 'all' else [args.model]
    from train_votemorph import main as train
    from infer_votemorph import main as infer
    results = []
    print(f'File checks passed: 3 training pairs, 2 validation pairs and 2 inference pairs from {args.eval_split}. Outputs: {session}', flush=True)
    from configuration_data import GNN_NAMES
    selected_runs = [(name, gnn) for name in selected for gnn in (GNN_NAMES if args.gnn_sweep else [args.intra_gnn])]
    extra = ['--cell-metrics' if args.cell_metrics else '--no-cell-metrics',
             '--progress' if args.progress else '--no-progress', '--progress-interval', str(args.progress_interval),
             '--train-metrics' if args.train_metrics else '--no-train-metrics']
    if args.label_ids_json:
        extra += ['--label-ids-json', args.label_ids_json]
    for name, gnn in selected_runs:
        args.intra_gnn = gnn
        run = session / (name + '_' + gnn if args.gnn_sweep else name)
        run.mkdir()
        try:
            checkpoint = train(common + _folders(args) + _options(args, ModelConfig, skip=('model',)) + _options(args, LossConfig) + extra + [
                '--model', name, '--train-pairs-json', str(session / 'train_pairs.json'),
                '--val-pairs-json', str(session / 'val_pairs.json'), '--epochs', '1', '--batch-size', '1',
                '--val-every', '1', '--prealign', args.prealign, '--normalization', args.normalization,
                '--seed', str(args.seed), '--output-dir', str(run / 'training'),
            ])
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            output = infer(common + _folders(args) + _test_folders(args) + [
                '--progress' if args.progress else '--no-progress', '--progress-interval', str(args.progress_interval),
                '--model', name, '--checkpoint', str(checkpoint), '--split', args.eval_split,
                '--pairs-json', str(session / 'inference_pairs.json'), '--limit', '2',
                '--output-dir', str(run / 'inference'),
            ])
            summary = _check_outputs(run, output, name)
            result = {'model': name, 'intra_gnn': gnn, 'status': 'passed', 'train_pairs': 3, 'validation_pairs': 2,
                      'epochs': 1, 'inference_pairs': 2, 'inference_split': args.eval_split,
                      'synthetic': args.synthetic, 'checkpoint': str(checkpoint), 'inference_dir': str(output),
                      'dice_mean': summary['dice_mean'], 'nonpositive_jacobian_mean': summary['nonpositive_jacobian_mean']}
            (run / 'smoke_result.json').write_text(json.dumps(result, indent=2, allow_nan=False))
            results.append(result)
            print(f'{name}: training, validation, checkpoint reload, inference and saved-output reevaluation passed.', flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as error:
            (run / 'smoke_result.json').write_text(json.dumps({'model': name, 'status': 'failed', 'exception': type(error).__name__, 'message': str(error)}, indent=2))
            raise
    (session / 'smoke_results.json').write_text(json.dumps(results, indent=2, allow_nan=False))
    print(f'Smoke results: {session}', flush=True)
    return session


if __name__ == '__main__':
    main()
