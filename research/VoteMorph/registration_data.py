import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset
from filelock import FileLock

from data import datasets, trans
from pair_selection import check_pair_files, subjects


def ants_module():
    try:
        import ants
    except ImportError as error:
        raise ImportError('Rigid and deeds_affine prealignment require antspyx. Install requirements-rigid.txt or use --prealign none for images already on the same grid.') from error
    return ants


def label_table(values=None):
    table = np.asarray(trans.Seg_norm().seg_table if values is None else values)
    if not np.issubdtype(table.dtype, np.integer):
        raise ValueError('Label IDs must be integers')
    table = table.astype(np.int64)
    if table.ndim != 1 or len(table) < 2 or table[0] != 0 or len(np.unique(table)) != len(table):
        raise ValueError('The label table must define unique label IDs with background 0 first')
    if np.any(table < 0) or np.any(table > np.iinfo(np.int32).max) or len(table) > np.iinfo(np.int16).max:
        raise ValueError('Use nonnegative int32 label IDs and at most 32767 classes')
    return table


class InputTransforms:
    def __init__(self, label_ids=None):
        self.segment = trans.Seg_norm()
        self.segment.seg_table = label_table(label_ids)
        self.cast = trans.NumpyType((np.float32, np.int16))
        self.order = np.argsort(self.segment.seg_table, kind='stable')
        self.sorted_ids = self.segment.seg_table[self.order]

    def __call__(self, values):
        """Check the pair and replace label IDs by their index in the label table.

        Same checks, errors and output as the per-label loop of trans.Seg_norm, done with one binary search per
        voxel instead of one pass over the volume per label (about 10x faster on a 36-label brain volume).
        """
        image, labels = values
        integer = np.issubdtype(labels.dtype, np.integer)
        if not np.isfinite(image).all() or not (integer or np.isfinite(labels).all()):
            raise ValueError('Nonfinite image or label values')
        if not integer and not np.array_equal(labels, np.rint(labels)):
            raise ValueError('Segmentation values must be integers')
        position = np.searchsorted(self.sorted_ids, labels).clip(max=len(self.sorted_ids) - 1)
        if not np.array_equal(self.sorted_ids[position], labels):
            unknown = np.setdiff1d(np.unique(labels), self.segment.seg_table)
            raise ValueError(f'Label IDs missing from the configured label table: {unknown.tolist()}')
        return self.cast([image, self.order[position].astype(labels.dtype)])


def as_ants(array, reference):
    ants = ants_module()
    ras_to_lps = np.diag([-1.0, -1.0, 1.0])
    basis = ras_to_lps @ reference.affine[:3, :3]
    spacing = np.linalg.norm(basis, axis=0)
    return ants.from_numpy(np.asarray(array, dtype=np.float32),
                           origin=tuple(ras_to_lps @ reference.affine[:3, 3]),
                           spacing=tuple(spacing), direction=basis / spacing,
                           has_components=array.ndim == 4)


def save_volume(array, reference, path, dtype=np.float32):
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    header.set_slope_inter(1, 0)
    header.set_intent('none')
    output = nib.Nifti1Image(np.asarray(array, dtype=dtype), reference.affine, header)
    output.set_qform(reference.affine, code=1)
    output.set_sform(reference.affine, code=1)
    nib.save(output, str(path))


def metadata(args, filename, require_labels=True):
    root = Path(args.root_dir)
    image = nib.load(str(root / args.images_dir / filename))
    if len(image.shape) != 3 or min(image.shape) < 2 or not np.isfinite(image.affine).all():
        raise ValueError(f'Invalid 3D NIfTI: {filename}')
    basis = image.affine[:3, :3]
    spacing = np.linalg.norm(basis, axis=0)
    if np.any(spacing <= 0) or abs(np.linalg.det(basis)) < 1e-8:
        raise ValueError(f'Invalid affine: {filename}')
    direction = basis / spacing
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-4):
        raise ValueError(f'Resample sheared images to an orthogonal voxel grid first: {filename}')
    for folder in [args.masks_dir] + ([args.labels_dir] if require_labels else []):
        companion = nib.load(str(root / folder / filename))
        if companion.shape != image.shape or not np.allclose(companion.affine, image.affine, atol=1e-4, rtol=0):
            raise ValueError(f'{folder}/{filename} is not aligned with its image')
    return image


def normalize(image, mask, method):
    image = np.asarray(image, dtype=np.float32)
    mask = mask > 0
    if not np.isfinite(image).all() or not mask.any():
        raise ValueError('Image contains nonfinite values or has an empty brain mask')
    values = image[mask]
    if float(np.ptp(values)) <= 1e-8:
        raise ValueError('Image has constant foreground intensity')
    if method == 'none':
        return np.where(mask, image, 0).astype(np.float32)
    if method == 'zscore':
        low, scale = float(values.mean()), float(values.std())
    else:
        low, high = (np.percentile(values, [1, 99]) if method == 'robust'
                     else (float(values.min()), float(values.max())))
        scale = high - low
    if scale <= 1e-8:
        raise ValueError('Image has constant foreground intensity')
    normalized = (image - low) / scale
    if method == 'robust':
        normalized = np.clip(normalized, 0, 1)
    return np.where(mask, normalized, 0).astype(np.float32)


class RegistrationPairs(Dataset):
    def __init__(self, args, pairs, preprocessing, require_labels=True):
        check_pair_files(args, pairs, 'Selected pairs', require_labels)
        self.args, self.pairs, self.preprocessing = args, pairs, preprocessing
        self.require_labels = require_labels
        self.references = {name: metadata(args, name, require_labels) for name in sorted(subjects(pairs))}
        self.raw = datasets.LabeledRegistrationDataset(
            pairs=pairs, root_dir=args.root_dir, images_dir=args.images_dir,
            masks_dir=args.masks_dir, labels_dir=args.labels_dir, transforms=InputTransforms(preprocessing['label_ids']),
        ) if require_labels else None
        self.rigid_paths = [None] * len(pairs)
        self.cache_paths = [None] * len(pairs)
        self._last_native = None   # (index, arrays) of the pair read last: validation scores the pair it has just loaded
        for index, pair in enumerate(pairs):
            fixed, moving = self.references[pair['fixed']], self.references[pair['moving']]
            if moving.header.get_xyzt_units()[0] != fixed.header.get_xyzt_units()[0]:
                raise ValueError('Moving and fixed NIfTI images must use the same spatial units')
            if fixed.header.get_xyzt_units()[0] != preprocessing.get('spatial_units', fixed.header.get_xyzt_units()[0]):
                raise ValueError('Fixed spatial units differ from the checkpoint training units')
            expected = tuple(preprocessing['native_shape'])
            if fixed.shape != expected:
                raise ValueError(f"Fixed {pair['fixed']} shape {fixed.shape} differs from training shape {expected}")
            if not np.allclose(fixed.affine[:3, :3], preprocessing['fixed_basis'], atol=1e-4, rtol=0):
                raise ValueError('Fixed spacing/orientation differs from the checkpoint training grid')
            if preprocessing['prealign'] in ('none', 'deeds_affine', 'deeds_affine_zsearch'):
                if moving.shape != fixed.shape or not np.allclose(moving.affine, fixed.affine, atol=1e-4, rtol=0):
                    raise ValueError(f"With --prealign {preprocessing['prealign']}, moving and fixed must share the same voxel grid")
            if preprocessing['prealign'] != 'none':
                self._prepare_rigid(index)

    def __len__(self):
        return len(self.pairs)

    def native_pair(self, index):
        if self._last_native is not None and self._last_native[0] == index:
            return dict(self._last_native[1])
        result = self._read_native_pair(index)
        self._last_native = (index, result)
        return dict(result)

    def _read_native_pair(self, index):
        pair = self.pairs[index]
        root = Path(self.args.root_dir)
        masks = {role + '_mask': np.asarray(nib.load(str(root / self.args.masks_dir / pair[role])).dataobj) > 0
                 for role in ('moving', 'fixed')}
        if self.raw is not None:
            values = self.raw[index]
            result = dict(zip(('moving', 'fixed', 'moving_labels', 'fixed_labels'),
                              (value[0].numpy() for value in values)))
        else:
            result = {role: np.asarray(self.references[pair[role]].dataobj, dtype=np.float32)
                      for role in ('moving', 'fixed')}
            result = {role: np.where(masks[role + '_mask'], value, 0).astype(np.float32)
                      for role, value in result.items()}
        for role in ('moving', 'fixed'):
            if not masks[role + '_mask'].any() or not np.isfinite(result[role]).all():
                raise ValueError(f'Invalid image or empty mask: {pair[role]}')
        return {**result, **masks}

    def _prepare_rigid(self, index):
        ants = ants_module()
        pair = self.pairs[index]
        identity = {'format': 2, 'pair': pair, 'seed': self.preprocessing['seed'],
                    'ants': ants.__version__, 'labels': self.require_labels,
                    'label_ids': self.preprocessing['label_ids'], 'files': []}
        deeds = self.preprocessing['prealign'] in ('deeds_affine', 'deeds_affine_zsearch')
        if deeds:   # the stored linearBCV matrix of this pair; only deeds caches carry these keys, so rigid keys are unchanged
            from deeds_affine import matrix as deeds_matrix
            written, matrix_file = deeds_matrix(self.args.root_dir, self.args.images_dir, pair, self.preprocessing['prealign'])
            identity.update(prealign=self.preprocessing['prealign'], deeds_matrix=hashlib.sha256(matrix_file.read_bytes()).hexdigest())
        for name in pair.values():
            folders = [self.args.images_dir, self.args.masks_dir] + ([self.args.labels_dir] if self.require_labels else [])
            for folder in folders:
                path = (Path(self.args.root_dir) / folder / name).resolve()
                stat = path.stat()
                identity['files'].append([str(path), stat.st_size, stat.st_mtime_ns])
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
        cache_root = Path(self.args.cache_dir).resolve()
        cache_root.mkdir(parents=True, exist_ok=True)
        cache = cache_root / key
        required = ['rigid.mat', 'moving.npy', 'moving_mask.npy', 'manifest.json']
        if self.require_labels:
            required.append('moving_labels.npy')
        with FileLock(str(cache_root / (key + ".lock"))):
            if not all((cache / name).is_file() for name in required):
                print(f"Preparing {self.preprocessing['prealign']} pair {index + 1}/{len(self.pairs)}: {pair}", flush=True)
                native = self.native_pair(index)
                fixed_meta, moving_meta = self.references[pair['fixed']], self.references[pair['moving']]
                fixed = as_ants(native['fixed'], fixed_meta)
                with TemporaryDirectory(prefix=key + '_', dir=cache_root) as temporary:
                    work = Path(temporary)
                    if deeds:   # the prealignment transform keeps the rigid file name, so evaluation composes it unchanged
                        from deeds_affine import write_transform
                        write_transform(written, fixed_meta.affine, moving_meta.affine, work / 'rigid.mat')
                        warped = ants.apply_transforms(fixed=fixed, moving=as_ants(native['moving'], moving_meta),
                                                       transformlist=[str(work / 'rigid.mat')], whichtoinvert=[False],
                                                       interpolator='linear', singleprecision=True)
                        np.save(work / 'moving.npy', warped.numpy().astype(np.float32))
                    else:
                        result = ants.registration(fixed=fixed, moving=as_ants(native['moving'], moving_meta),
                                                   type_of_transform='Rigid', aff_metric='mattes',
                                                   random_seed=self.preprocessing['seed'], singleprecision=True,
                                                   outprefix=str(work / 'ants_'), verbose=False)
                        if len(result['fwdtransforms']) != 1:
                            raise RuntimeError('ANTs rigid registration did not produce one transform')
                        shutil.copyfile(result['fwdtransforms'][0], work / 'rigid.mat')
                        np.save(work / 'moving.npy', result['warpedmovout'].numpy().astype(np.float32))
                    for name in ['moving_mask'] + (['moving_labels'] if self.require_labels else []):
                        warped = ants.apply_transforms(fixed=fixed, moving=as_ants(native[name], moving_meta),
                                                       transformlist=[str(work / 'rigid.mat')],
                                                       whichtoinvert=[False], interpolator='nearestNeighbor')
                        np.save(work / (name + '.npy'), np.rint(warped.numpy()).astype(np.int16))
                    (work / 'manifest.json').write_text(json.dumps(identity, indent=2))
                    cache.mkdir(parents=True, exist_ok=True)
                    for name in required:
                        os.replace(work / name, cache / name)
        self.rigid_paths[index] = cache / 'rigid.mat'
        self.cache_paths[index] = cache

    def __getitem__(self, index):
        native = self.native_pair(index)
        cache = self.cache_paths[index]
        if cache is not None:
            for name in ['moving', 'moving_mask'] + (['moving_labels'] if self.require_labels else []):
                native[name] = np.load(cache / (name + '.npy'), allow_pickle=False)
        fixed_meta = self.references[self.pairs[index]['fixed']]
        output = {'index': index, 'affine': torch.as_tensor(fixed_meta.affine.copy(), dtype=torch.float32)}
        for role in ('moving', 'fixed'):
            normalized = normalize(native[role], native[role + '_mask'], self.preprocessing['normalization'])
            output[role] = torch.from_numpy(np.ascontiguousarray(normalized))[None]
            output[role + '_mask'] = torch.from_numpy(np.ascontiguousarray(native[role + '_mask'] > 0))[None]
            if self.require_labels:
                output[role + '_labels'] = torch.from_numpy(np.ascontiguousarray(native[role + '_labels'], dtype=np.int64))[None]
        return output
