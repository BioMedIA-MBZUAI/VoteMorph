import hashlib
import json
import os
import shutil
from pathlib import Path

import ants
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

import models
from data import datasets, trans, utils_dataset


ROOT_DIR = '/path/to/datasets/OASIS/'


def add_data_arguments(parser):
    parser.add_argument('--root-dir', default=ROOT_DIR)
    parser.add_argument('--images-dir', default='imagesTr')
    parser.add_argument('--masks-dir', default='masksTr')
    parser.add_argument('--labels-dir', default='labelsTr')
    parser.add_argument('--dataset-json', default='OASIS_dataset.json')
    parser.add_argument('--cache-dir', default='vxm_rigid_cache')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--workers', type=int, default=0)


def select_pairs(args, split, pairs_json=None, ratio=1.0, limit=None):
    if pairs_json:
        pairs = json.loads(Path(pairs_json).read_text())
        if not isinstance(pairs, list):
            raise ValueError('A pairs JSON must contain a list of fixed/moving dictionaries')
    else:
        info = utils_dataset.ANY_Dataset(args.root_dir, args.dataset_json)
        if split == 'train':
            if not 0 < ratio <= 1:
                raise ValueError('Training ratio must be in (0, 1]')
            pairs = info.get_training_pairs_ratio(ratio=ratio)
        elif split == 'val':
            pairs = info.validation_pairs
        else:
            pairs = info.testing_pairs
    pairs = [{role: Path(p[role]).name for role in ('fixed', 'moving')} for p in pairs]
    if limit is not None:
        if limit < 1:
            raise ValueError('Pair limit must be positive')
        if len(pairs) < limit:
            raise ValueError(f'Requested {limit} {split} pairs, but only {len(pairs)} are available')
        pairs = pairs[:limit]
    if not pairs:
        raise ValueError(f'No pairs selected for {split}')
    if any(p['fixed'] == p['moving'] for p in pairs):
        raise ValueError('Self-registration pairs are not supported')
    return pairs


def label_table():
    labels = np.asarray(trans.Seg_norm().seg_table, dtype=np.int64)
    if labels[0] != 0 or len(np.unique(labels)) != len(labels):
        raise ValueError('seg_table must contain unique labels with background first')
    return labels


class InputTransforms:
    def __init__(self):
        self.segment = trans.Seg_norm()
        self.cast = trans.NumpyType((np.float32, np.int16))

    def __call__(self, values):
        image, labels = values
        if not np.isfinite(image).all() or not np.isfinite(labels).all():
            raise ValueError('Input contains nonfinite values')
        if not np.any(image != 0):
            raise ValueError('Image is empty after brain masking')
        unknown = np.setdiff1d(np.unique(labels), self.segment.seg_table)
        if unknown.size:
            raise ValueError(f'Labels absent from data/trans.py seg_table: {unknown.tolist()}')
        return self.cast(self.segment([image, labels]))


def metadata(args, filename):
    root = Path(args.root_dir)
    image = nib.load(str(root / args.images_dir / filename))
    if len(image.shape) != 3 or min(image.shape) < 2:
        raise ValueError(f'Expected a nondegenerate 3D image: {filename}')
    matrix = image.affine[:3, :3]
    spacing = np.linalg.norm(matrix, axis=0)
    if not np.isfinite(image.affine).all() or np.any(spacing <= 0):
        raise ValueError(f'Invalid image affine: {filename}')
    direction = matrix / spacing
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-4):
        raise ValueError(f'Sheared image requires resampling first: {filename}')
    for folder in (args.masks_dir, args.labels_dir):
        other = nib.load(str(root / folder / filename))
        if other.shape != image.shape or not np.allclose(other.affine, image.affine, atol=1e-4, rtol=0):
            raise ValueError(f'{folder}/{filename} is not aligned with its image')
    return image


def as_ants(array, reference):
    lps = np.diag([-1.0, -1.0, 1.0])
    matrix = lps @ reference.affine[:3, :3]
    spacing = np.linalg.norm(matrix, axis=0)
    return ants.from_numpy(
        np.asarray(array, dtype=np.float32),
        origin=tuple(lps @ reference.affine[:3, 3]),
        spacing=tuple(spacing), direction=matrix / spacing,
        has_components=array.ndim == 4,
    )


def save_volume(array, reference, path, dtype=np.float32):
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    header.set_slope_inter(1, 0)
    nib.save(nib.Nifti1Image(np.asarray(array, dtype=dtype), reference.affine, header), str(path))


def normalize(image, method):
    if method == 'none':
        return image
    foreground = image != 0
    values = image[foreground]
    if values.numel() == 0:
        raise ValueError('Image is empty after brain masking')
    low, high = values.min(), values.max()
    if high <= low:
        raise ValueError('Image has constant foreground intensity')
    return torch.where(foreground, (image - low) / (high - low), 0.0)


class RegistrationPairs(Dataset):
    def __init__(self, args, pairs, config, training=False):
        self.args, self.pairs, self.config = args, pairs, config
        cls = datasets.JHUBrainDataset if training else datasets.JHUBrainInferDataset
        self.raw = cls(
            pairs=pairs, root_dir=args.root_dir, images_dir=args.images_dir,
            masks_dir=args.masks_dir, labels_dir=args.labels_dir,
            transforms=InputTransforms(),
        )
        self.references = {name: metadata(args, name) for p in pairs for name in p.values()}
        self.rigid_paths = [None] * len(pairs)
        self.image_paths = [None] * len(pairs)
        native = tuple(config['native_shape'])
        for i, pair in enumerate(pairs):
            fixed, moving = self.references[pair['fixed']], self.references[pair['moving']]
            if fixed.shape != native:
                raise ValueError(f"Fixed image {pair['fixed']} has shape {fixed.shape}; expected {native}")
            if not np.allclose(fixed.affine[:3, :3], config['fixed_basis'], atol=1e-4, rtol=0):
                raise ValueError('Fixed image spacing/orientation differs from the training grid')
            if config['prealign'] == 'none':
                if moving.shape != fixed.shape or not np.allclose(moving.affine, fixed.affine, atol=1e-4, rtol=0):
                    raise ValueError('Without rigid prealignment, moving and fixed must share the same voxel grid')
                continue
            identity = {'pair': pair, 'seed': config['seed'], 'ants': ants.__version__, 'cache_format': 1}
            identity['files'] = []
            for name in pair.values():
                for folder in (args.images_dir, args.masks_dir):
                    path = (Path(args.root_dir) / folder / name).resolve()
                    stat = path.stat()
                    identity['files'].append([str(path), stat.st_size, stat.st_mtime_ns])
            key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
            cache = Path(args.cache_dir).resolve() / key
            cache.mkdir(parents=True, exist_ok=True)
            transform_path, image_path = cache / 'rigid.mat', cache / 'moving.npy'
            if not (transform_path.is_file() and image_path.is_file()):
                print(f'Preparing rigid pair {i + 1}/{len(pairs)}: {pair}', flush=True)
                values = self.raw[i]
                result = ants.registration(
                    fixed=as_ants(values[1][0].numpy(), fixed),
                    moving=as_ants(values[0][0].numpy(), moving),
                    type_of_transform='Rigid', aff_metric='mattes',
                    random_seed=config['seed'], singleprecision=True,
                    outprefix=str(cache / 'ants_'), verbose=False,
                )
                if len(result['fwdtransforms']) != 1:
                    raise RuntimeError('Expected one rigid transform from ANTs')
                shutil.copyfile(result['fwdtransforms'][0], transform_path)
                temporary = cache / 'moving.tmp.npy'
                np.save(temporary, result['warpedmovout'].numpy().astype(np.float32))
                os.replace(temporary, image_path)
                (cache / 'manifest.json').write_text(json.dumps(identity, indent=2))
            self.rigid_paths[i], self.image_paths[i] = transform_path, image_path

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        values = self.raw[index]
        moving, fixed = values[:2]
        if self.image_paths[index] is not None:
            moving = torch.from_numpy(np.load(self.image_paths[index]))[None]
        if tuple(moving.shape[1:]) != tuple(self.config['native_shape']):
            raise ValueError('Unexpected preprocessed moving image shape')
        method = self.config['normalization']
        return normalize(moving, method), normalize(fixed, method), index


def pad(image, shape):
    widths = [size - current for size, current in zip(shape, image.shape[2:])]
    if min(widths) < 0:
        raise ValueError('Input exceeds checkpoint image shape')
    return F.pad(image, (0, widths[2], 0, widths[1], 0, widths[0]))


def crop(image, shape):
    return image[..., :shape[0], :shape[1], :shape[2]]


def predict(model, moving, fixed, config):
    warped, flow = model(torch.cat([pad(moving, config['padded_shape']), pad(fixed, config['padded_shape'])], dim=1))
    return crop(warped, config['native_shape']), crop(flow, config['native_shape'])


def make_model(config, device):
    if config['model'] != 'VxmDense_2':
        raise ValueError('This pipeline expects the supplied VxmDense_2 model')
    return models.VxmDense_2(tuple(config['padded_shape'])).to(device)


def load_model_state(model, state):
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys or any(not key.endswith('.grid') for key in result.missing_keys):
        raise ValueError(f'Checkpoint architecture mismatch: {result}')


def save_checkpoint(path, model, optimizer, config, epoch, best_dice, generator):
    state = {k: v for k, v in model.state_dict().items() if not k.endswith('.grid')}
    payload = dict(
        format_version=1, state_dict=state, optimizer=optimizer.state_dict(),
        config=config, epoch=epoch, best_dice=best_dice,
        generator_state=generator.get_state(), torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format_version') != 1:
        raise ValueError('Use a checkpoint produced by this train_vxm.py; old checkpoints lack preprocessing metadata')
    if checkpoint['config']['label_ids'] != label_table().tolist():
        raise ValueError('Checkpoint label table differs from data/trans.py')
    return checkpoint


def dice_scores(prediction, target, classes):
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError('Nonfinite segmentation values')
    if not np.allclose(prediction, np.rint(prediction)) or not np.allclose(target, np.rint(target)):
        raise ValueError('Segmentation values must be integer class indices')
    prediction, target = np.rint(prediction).astype(np.int64), np.rint(target).astype(np.int64)
    if prediction.shape != target.shape:
        raise ValueError('Prediction and target shapes differ')
    if min(prediction.min(), target.min()) < 0 or max(prediction.max(), target.max()) >= classes:
        raise ValueError('Invalid segmentation class index')
    denominator = np.bincount(prediction.ravel(), minlength=classes) + np.bincount(target.ravel(), minlength=classes)
    intersections = np.bincount(prediction[prediction == target], minlength=classes)
    scores = np.full(classes, np.nan)
    np.divide(2.0 * intersections, denominator, out=scores, where=denominator > 0)
    if not np.isfinite(scores[1:]).any():
        raise ValueError('No foreground labels for evaluation')
    return float(np.nanmean(scores[1:])), scores[1:]


def evaluate_flow(dataset, index, flow, work_dir, save_outputs=True):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    pair = dataset.pairs[index]
    moving, fixed, moving_labels, fixed_labels = [v[0].numpy() for v in dataset.raw[index]]
    fixed_meta, moving_meta = dataset.references[pair['fixed']], dataset.references[pair['moving']]
    if flow.shape != (3, *fixed.shape) or not np.isfinite(flow).all():
        raise ValueError('Invalid learned displacement field')
    fixed_ants, moving_ants = as_ants(fixed, fixed_meta), as_ants(moving, moving_meta)
    basis = np.diag([-1.0, -1.0, 1.0]) @ fixed_meta.affine[:3, :3]
    physical = np.einsum('ij,jxyz->xyzi', basis, flow).astype(np.float32)
    warp_path = work_dir / 'vxm_warp.nii.gz'
    ants.image_write(as_ants(physical, fixed_meta), str(warp_path))
    forward = [str(warp_path)]
    if dataset.rigid_paths[index] is not None:
        rigid_path = work_dir / 'rigid_transform.mat'
        shutil.copyfile(dataset.rigid_paths[index], rigid_path)
        forward.append(str(rigid_path))
    options = dict(fixed=fixed_ants, transformlist=forward, whichtoinvert=[False] * len(forward), singleprecision=True)
    warped_labels = ants.apply_transforms(
        moving=as_ants(moving_labels, moving_meta), interpolator='nearestNeighbor', **options,
    )
    mean_dice, scores = dice_scores(warped_labels.numpy(), fixed_labels, len(dataset.config['label_ids']))
    if not save_outputs:
        return mean_dice, None, scores
    save_volume(moving, moving_meta, work_dir / 'moving.nii.gz')
    save_volume(fixed, fixed_meta, work_dir / 'fixed.nii.gz')
    save_volume(fixed_labels, fixed_meta, work_dir / 'fixed_labels.nii.gz', np.int16)
    save_volume(warped_labels.numpy(), fixed_meta, work_dir / 'warped_labels.nii.gz', np.int16)
    warped_image = ants.apply_transforms(moving=moving_ants, interpolator='linear', **options)
    ants.image_write(warped_image, str(work_dir / 'warped_image.nii.gz'))
    composed = ants.apply_transforms(moving=moving_ants, compose=str(work_dir / 'composed_'), **options)
    if composed is None or not Path(composed).is_file():
        raise RuntimeError('ANTs failed to compose the rigid and learned transforms')
    composite_path = work_dir / 'displacement.nii.gz'
    shutil.move(composed, composite_path)
    jacobian = ants.create_jacobian_determinant_image(fixed_ants, str(composite_path), do_log=False, geom=True)
    values = jacobian.numpy()
    if values.shape != fixed.shape or not np.isfinite(values).all():
        raise ValueError('Invalid Jacobian determinant map')
    ants.image_write(jacobian, str(work_dir / 'jacobian.nii.gz'))
    (work_dir / 'transforms.json').write_text(json.dumps({
        'direction': 'moving_to_fixed', 'pair': pair,
        'forward': [Path(p).name for p in forward],
        'displacement': composite_path.name,
        'convention': 'fixed-domain pull displacement, physical LPS components in image spatial units',
        'label_values': 'indices into checkpoint label_ids',
    }, indent=2))
    return mean_dice, float(np.mean(values <= 0)), scores
