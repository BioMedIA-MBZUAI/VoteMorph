import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates


def absent_label_rule(root_dir, dataset_json='dataset.json'):
    """'skip' when the dataset manifest sets "absent_labels": "skip", else 'score' (the default for every dataset)."""
    path = Path(root_dir) / dataset_json
    rule = json.loads(path.read_text()).get('absent_labels', 'score') if path.is_file() else 'score'
    if rule not in ('score', 'skip'):
        raise ValueError(f'absent_labels must be score or skip, not {rule!r}')
    return rule


def skipped_labels(moving_labels, fixed_labels, num_classes, rule):
    """Classes left out of Dice, HD95 and ASSD: with rule 'skip', those absent from the moving or the fixed input
    labels (a label lost by the warp is still scored). None with rule 'score'."""
    if rule == 'score':
        return None
    skip = np.zeros(num_classes, dtype=bool)
    for labels in (moving_labels, fixed_labels):
        skip |= np.bincount(np.rint(np.asarray(labels)).astype(np.int64).ravel(), minlength=num_classes)[:num_classes] == 0
    skip[0] = False
    return skip


def dice_scores(prediction, target, num_classes, skip=None):
    if prediction.shape != target.shape or not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError('Invalid segmentation shape or nonfinite values')
    if not np.allclose(prediction, np.rint(prediction)) or not np.allclose(target, np.rint(target)):
        raise ValueError('Dice requires integer segmentation indices')
    prediction, target = np.rint(prediction).astype(np.int64), np.rint(target).astype(np.int64)
    if min(prediction.min(), target.min()) < 0 or max(prediction.max(), target.max()) >= num_classes:
        raise ValueError('Segmentation indices exceed the configured label table')
    count = np.bincount(prediction.ravel(), minlength=num_classes) + np.bincount(target.ravel(), minlength=num_classes)
    intersection = np.bincount(prediction[prediction == target], minlength=num_classes)
    values = np.full(num_classes, np.nan)
    np.divide(2 * intersection, count, out=values, where=count > 0)
    if skip is not None:
        values[np.asarray(skip, dtype=bool)] = np.nan
    finite = np.isfinite(values[1:])
    return (float(values[1:][finite].mean()) if finite.any() else None), values[1:]


def warp_numpy(image, displacement, order=1, slab_size=16, mode='constant'):
    if displacement.shape != (3, *image.shape):
        raise ValueError('Warp shape mismatch')
    output = np.empty(image.shape, dtype=np.float32)
    for start in range(0, image.shape[0], slab_size):
        stop = min(start + slab_size, image.shape[0])
        axes = (np.arange(start, stop), np.arange(image.shape[1]), np.arange(image.shape[2]))
        coordinates = np.stack(np.meshgrid(*axes, indexing='ij'), axis=0).astype(np.float32)
        coordinates += displacement[:, start:stop]
        output[start:stop] = map_coordinates(image, coordinates, order=order, mode=mode,
                                              cval=0.0, prefilter=False)
    return output


def jacobian_numpy(displacement):
    if displacement.ndim != 4 or displacement.shape[0] != 3 or min(displacement.shape[1:]) < 2:
        raise ValueError('Expected a [3,I,J,K] displacement')
    if not np.isfinite(displacement).all():
        raise ValueError('Nonfinite displacement')
    rows = [[np.gradient(displacement[component], axis=axis, edge_order=1) + float(component == axis)
             for axis in range(3)] for component in range(3)]
    a, b, c = rows
    return a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])


def image_scores(warped, fixed, mask):
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError('Empty evaluation mask')
    x, y = warped[mask].astype(np.float64), fixed[mask].astype(np.float64)
    mse = float(np.mean((x - y) ** 2))
    x, y = x - x.mean(), y - y.mean()
    denominator = np.sqrt(np.dot(x, x) * np.dot(y, y))
    return {'mse': mse, 'ncc': float(np.dot(x, y) / denominator) if denominator > 0 else None}


def deformation_scores(jacobian, brain_mask=None):
    jacobian = np.asarray(jacobian)
    if jacobian.ndim != 3 or jacobian.size == 0 or not np.isfinite(jacobian).all():
        raise ValueError('Invalid Jacobian map')
    if brain_mask is not None and np.asarray(brain_mask).shape != jacobian.shape:
        raise ValueError('Brain mask and Jacobian map shapes differ')
    inside = jacobian[np.asarray(brain_mask, dtype=bool)] if brain_mask is not None else np.empty(0)
    positive = jacobian[jacobian > 0]
    brain_positive = inside[inside > 0]
    return {
        'nonpositive_jacobian': float(np.mean(jacobian <= 0)),
        'negative_jacobian': float(np.mean(jacobian < 0)),
        'nonpositive_jacobian_brain': float(np.mean(inside <= 0)) if inside.size else None,
        'jacobian_min': float(jacobian.min()),
        'jacobian_mean': float(jacobian.mean()),
        'log_jacobian_std_positive': float(np.std(np.log(positive))) if positive.size else None,
        'log_jacobian_std_positive_brain': float(np.std(np.log(brain_positive))) if brain_positive.size else None,
        'jacobian_positive_voxels': int(positive.size),
        'jacobian_brain_voxels': int(inside.size),
        'jacobian_positive_brain_voxels': int(brain_positive.size),
        'brain_jacobian_status': 'mask_absent' if brain_mask is None else 'mask_empty' if not inside.size else 'no_positive_determinants' if not brain_positive.size else 'available',
    }


def cell_deformation_scores(displacement, brain_mask=None):
    from cell_geometry import TETRAHEDRA, corner_slices, determinant_columns
    if displacement.ndim != 4 or displacement.shape[0] != 3 or min(displacement.shape[1:]) < 2:
        raise ValueError('Cell folding expects a [3,I,J,K] field')
    if not np.isfinite(displacement).all():
        raise ValueError('Nonfinite displacement')
    shape = tuple(n - 1 for n in displacement.shape[1:])
    folded = np.zeros(shape, dtype=bool)
    bad_count, minimum = 0, float('inf')
    for vertices, sign in TETRAHEDRA:
        origin = displacement[(slice(None), *corner_slices(vertices[0]))]
        columns = [displacement[(slice(None), *corner_slices(vertex))] - origin +
                   np.asarray(vertex, dtype=displacement.dtype)[:, None, None, None]
                   for vertex in vertices[1:]]
        determinant = sign * determinant_columns(*columns)
        nonpositive = determinant <= 0
        folded |= nonpositive
        bad_count += int(nonpositive.sum())
        minimum = min(minimum, float(determinant.min()))
    result = {'cell_fold_fraction': float(folded.mean()),
              'tetrahedron_nonpositive_fraction': bad_count / (6 * folded.size),
              'cell_jacobian_min': minimum}
    if brain_mask is not None:
        if brain_mask.shape != displacement.shape[1:]:
            raise ValueError('Cell folding mask shape differs from the field')
        region = np.zeros(shape, dtype=bool)
        for corner in np.ndindex(2, 2, 2):
            region |= np.asarray(brain_mask[corner_slices(corner)], dtype=bool)
        result['cell_fold_fraction_brain'] = float(folded[region].mean()) if region.any() else None
    return result


# Torch versions of the validation metrics above, for scoring on the GPU that produced the field.
# They follow the numpy definitions exactly (same stencils, rounding and edge rules); results agree
# up to float32 rounding, and the numpy functions remain the reference used at test time.

def dice_scores_torch(prediction, target, num_classes, skip=None):
    import torch
    if prediction.shape != target.shape or not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError('Invalid segmentation shape or nonfinite values')
    if not torch.allclose(prediction, prediction.round()) or not torch.allclose(target, target.round()):
        raise ValueError('Dice requires integer segmentation indices')
    prediction, target = prediction.round().long().ravel(), target.round().long().ravel()
    if min(prediction.min(), target.min()) < 0 or max(prediction.max(), target.max()) >= num_classes:
        raise ValueError('Segmentation indices exceed the configured label table')
    count = torch.bincount(prediction, minlength=num_classes) + torch.bincount(target, minlength=num_classes)
    intersection = torch.bincount(prediction[prediction == target], minlength=num_classes)
    count, intersection = count.cpu().numpy(), intersection.cpu().numpy()
    values = np.full(num_classes, np.nan)
    np.divide(2 * intersection, count, out=values, where=count > 0)
    if skip is not None:
        values[np.asarray(skip, dtype=bool)] = np.nan
    finite = np.isfinite(values[1:])
    return (float(values[1:][finite].mean()) if finite.any() else None), values[1:]


def warp_labels_torch(labels, displacement):
    """Nearest-neighbour pull warp equal to warp_numpy(order=0): round half up, zero outside [0, n-1] on any axis."""
    import torch
    if tuple(displacement.shape) != (3, *labels.shape):
        raise ValueError('Warp shape mismatch')
    inside = torch.ones(labels.shape, dtype=torch.bool, device=labels.device)
    index = torch.zeros(labels.shape, dtype=torch.long, device=labels.device)
    for axis, size in enumerate(labels.shape):
        grid = torch.arange(size, dtype=torch.float32, device=labels.device).reshape([-1 if i == axis else 1 for i in range(3)])
        # float32 sum as in warp_numpy, then float64 rounding as in scipy's map_coordinates
        coordinate = (grid + displacement[axis].float()).double()
        inside &= (coordinate >= 0) & (coordinate <= size - 1)
        index = index * size + torch.floor(coordinate + 0.5).clamp(0, size - 1).long()
    return torch.where(inside, labels.reshape(-1)[index], torch.zeros((), dtype=labels.dtype, device=labels.device))


def jacobian_torch(displacement):
    import torch
    if displacement.ndim != 4 or displacement.shape[0] != 3 or min(displacement.shape[1:]) < 2:
        raise ValueError('Expected a [3,I,J,K] displacement')
    if not torch.isfinite(displacement).all():
        raise ValueError('Nonfinite displacement')
    rows = [[torch.gradient(displacement[component], dim=axis, edge_order=1)[0] + float(component == axis)
             for axis in range(3)] for component in range(3)]
    a, b, c = rows
    return a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])


def deformation_scores_torch(jacobian, brain_mask=None):
    import torch
    if jacobian.ndim != 3 or jacobian.numel() == 0 or not torch.isfinite(jacobian).all():
        raise ValueError('Invalid Jacobian map')
    if brain_mask is not None and tuple(brain_mask.shape) != tuple(jacobian.shape):
        raise ValueError('Brain mask and Jacobian map shapes differ')
    inside = jacobian[brain_mask.bool()] if brain_mask is not None else jacobian.new_empty(0)
    positive = jacobian[jacobian > 0]
    brain_positive = inside[inside > 0]
    def fraction(values):
        return float(values.double().mean())
    def log_std(values):
        return float(torch.log(values).double().std(correction=0))
    return {
        'nonpositive_jacobian': fraction(jacobian <= 0),
        'negative_jacobian': fraction(jacobian < 0),
        'nonpositive_jacobian_brain': fraction(inside <= 0) if inside.numel() else None,
        'jacobian_min': float(jacobian.min()),
        'jacobian_mean': float(jacobian.double().mean()),
        'log_jacobian_std_positive': log_std(positive) if positive.numel() else None,
        'log_jacobian_std_positive_brain': log_std(brain_positive) if brain_positive.numel() else None,
        'jacobian_positive_voxels': int(positive.numel()),
        'jacobian_brain_voxels': int(inside.numel()),
        'jacobian_positive_brain_voxels': int(brain_positive.numel()),
        'brain_jacobian_status': 'mask_absent' if brain_mask is None else 'mask_empty' if not inside.numel() else 'no_positive_determinants' if not brain_positive.numel() else 'available',
    }


def cell_deformation_scores_torch(displacement, brain_mask=None):
    import torch
    from cell_geometry import TETRAHEDRA, corner_slices, determinant_columns
    if displacement.ndim != 4 or displacement.shape[0] != 3 or min(displacement.shape[1:]) < 2:
        raise ValueError('Cell folding expects a [3,I,J,K] field')
    if not torch.isfinite(displacement).all():
        raise ValueError('Nonfinite displacement')
    shape = tuple(n - 1 for n in displacement.shape[1:])
    folded = torch.zeros(shape, dtype=torch.bool, device=displacement.device)
    bad_count, minimum = 0, float('inf')
    for vertices, sign in TETRAHEDRA:
        origin = displacement[(slice(None), *corner_slices(vertices[0]))]
        columns = [displacement[(slice(None), *corner_slices(vertex))] - origin +
                   torch.tensor(vertex, dtype=displacement.dtype, device=displacement.device)[:, None, None, None]
                   for vertex in vertices[1:]]
        determinant = sign * determinant_columns(*columns)
        nonpositive = determinant <= 0
        folded |= nonpositive
        bad_count += int(nonpositive.sum())
        minimum = min(minimum, float(determinant.min()))
    result = {'cell_fold_fraction': float(folded.double().mean()),
              'tetrahedron_nonpositive_fraction': bad_count / (6 * folded.numel()),
              'cell_jacobian_min': minimum}
    if brain_mask is not None:
        if tuple(brain_mask.shape) != tuple(displacement.shape[1:]):
            raise ValueError('Cell folding mask shape differs from the field')
        region = torch.zeros(shape, dtype=torch.bool, device=displacement.device)
        for corner in np.ndindex(2, 2, 2):
            region |= brain_mask[corner_slices(corner)].bool()
        result['cell_fold_fraction_brain'] = float(folded[region].double().mean()) if region.any() else None
    return result


ADDITIONAL_METRICS_VERSION = 'surface-intensity-v1'


def surface_spacing(affine, spatial_units):
    basis = np.asarray(affine, dtype=np.float64)[:3, :3]
    spacing = np.linalg.norm(basis, axis=0)
    if not np.isfinite(basis).all() or np.any(spacing <= 0):
        raise ValueError('Invalid affine for surface distances')
    directions = basis / spacing
    if not np.allclose(directions.T @ directions, np.eye(3), atol=1e-5):
        raise ValueError('Surface distances require an orthogonal voxel grid; a sheared affine is unsupported')
    factors = {'mm': 1.0, 'meter': 1000.0, 'micron': 0.001}
    if spatial_units in factors:
        return spacing * factors[spatial_units], 'mm'
    return spacing, 'unknown'


def _surface_distances(prediction, target, spacing):
    from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
    union = prediction | target
    slices = []
    for axis in range(3):
        positions = np.flatnonzero(np.any(union, axis=tuple(i for i in range(3) if i != axis)))
        slices.append(slice(max(0, positions[0] - 1), min(union.shape[axis], positions[-1] + 2)))
    del union
    prediction, target = prediction[tuple(slices)], target[tuple(slices)]
    structure = generate_binary_structure(3, 1)
    a = prediction ^ binary_erosion(prediction, structure=structure, border_value=0)
    b = target ^ binary_erosion(target, structure=structure, border_value=0)
    distances_a = distance_transform_edt(~b, sampling=spacing)[a]
    distances_b = distance_transform_edt(~a, sampling=spacing)[b]
    distances = np.concatenate((distances_a, distances_b))
    return float(np.percentile(distances, 95)), float(distances.mean())


def _metric_number(value):
    if value is None:
        return None
    if np.isnan(value):
        return None
    if np.isposinf(value):
        return '+inf'
    if np.isneginf(value):
        return '-inf'
    return float(value)


def surface_scores(prediction, target, label_ids, spacing, skip=None):
    prediction, target = np.asarray(prediction), np.asarray(target)
    spacing = np.asarray(spacing, dtype=np.float64)
    if prediction.ndim != 3 or prediction.shape != target.shape:
        raise ValueError('Surface metrics require matching 3D label arrays')
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('Surface spacing must contain three finite positive values')
    if len(label_ids) < 2 or label_ids[0] != 0 or len(set(label_ids)) != len(label_ids):
        raise ValueError('Expected a unique label table beginning with background 0')
    dice_scores(prediction, target, len(label_ids))
    prediction, target = np.rint(prediction).astype(np.int32), np.rint(target).astype(np.int32)
    hd95, assd = [], []
    result = {}
    counts = {'surface_labels_present_both': 0, 'surface_labels_absent_both': 0,
              'surface_labels_missing_prediction': 0, 'surface_labels_missing_target': 0}
    if skip is not None:
        counts['surface_labels_skipped'] = 0
    for index, original_id in enumerate(label_ids[1:], start=1):
        a, b = prediction == index, target == index
        present_a, present_b = bool(a.any()), bool(b.any())
        if skip is not None and skip[index]:
            counts['surface_labels_skipped'] += 1
            h, s = None, None
        elif not present_a and not present_b:
            counts['surface_labels_absent_both'] += 1
            h, s = None, None
        elif not present_a or not present_b:
            counts['surface_labels_missing_prediction' if not present_a else 'surface_labels_missing_target'] += 1
            h, s = float('inf'), float('inf')
        else:
            counts['surface_labels_present_both'] += 1
            h, s = _surface_distances(a, b, spacing)
        result[f'hd95_label_{original_id}'] = _metric_number(h)
        result[f'assd_label_{original_id}'] = _metric_number(s)
        if h is not None:
            hd95.append(h)
            assd.append(s)
    result.update(counts)
    result['hd95'] = _metric_number(np.mean(hd95)) if hd95 else None
    result['assd'] = _metric_number(np.mean(assd)) if assd else None
    return result


def _ssim_roi(warped, fixed, mask, data_range, slab_size):
    from scipy.ndimage import gaussian_filter
    if slab_size < 1:
        raise ValueError('SSIM slab size must be positive')
    radius, total, count = 5, 0.0, 0
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    for start in range(0, fixed.shape[0], slab_size):
        stop = min(start + slab_size, fixed.shape[0])
        region = mask[start:stop]
        if not region.any():
            continue
        low, high = max(0, start - radius), min(fixed.shape[0], stop + radius)
        x = np.asarray(warped[low:high], dtype=np.float64)
        y = np.asarray(fixed[low:high], dtype=np.float64)
        options = dict(sigma=1.5, truncate=3.5, mode='reflect')
        ux, uy = gaussian_filter(x, **options), gaussian_filter(y, **options)
        vx = gaussian_filter(x * x, **options) - ux * ux
        vy = gaussian_filter(y * y, **options) - uy * uy
        covariance = gaussian_filter(x * y, **options) - ux * uy
        np.maximum(vx, 0, out=vx)
        np.maximum(vy, 0, out=vy)
        limit = np.sqrt(vx * vy)
        covariance = np.clip(covariance, -limit, limit)
        score = ((2 * ux * uy + c1) * (2 * covariance + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
        values = score[start - low:stop - low][region]
        total += float(values.sum())
        count += values.size
    return total / count


def extended_image_scores(warped, fixed, mask, data_range=None, slab_size=16):
    warped, fixed, mask = np.asarray(warped), np.asarray(fixed), np.asarray(mask, dtype=bool)
    if fixed.ndim != 3 or fixed.shape != warped.shape or mask.shape != fixed.shape:
        raise ValueError('Image metrics require matching 3D images and mask')
    if not np.isfinite(warped).all() or not np.isfinite(fixed).all() or not mask.any():
        raise ValueError('Image metrics require finite images and a nonempty mask')
    x, y = warped[mask].astype(np.float64), fixed[mask].astype(np.float64)
    if data_range is None:
        data_range = float(y.max() - y.min())
    if not np.isfinite(data_range) or data_range < 0:
        raise ValueError('Image data range must be finite and nonnegative')
    difference = x - y
    mse = float(np.mean(difference * difference))
    result = {'mae_raw': float(np.mean(np.abs(difference))), 'rmse_raw': float(np.sqrt(mse)),
              'ssim': None, 'psnr': None, 'image_metric_data_range': float(data_range)}
    if data_range == 0:
        return result
    result['psnr'] = '+inf' if mse == 0 else float(20 * np.log10(data_range) - 10 * np.log10(mse))
    result['ssim'] = float(_ssim_roi(warped, fixed, mask, data_range, slab_size))
    return result


def additional_pair_scores(warped, fixed, prealigned, mask, affine, spatial_units,
                           label_ids=None, warped_labels=None, fixed_labels=None, prealigned_labels=None, skip=None):
    result = {'additional_metrics_version': ADDITIONAL_METRICS_VERSION,
              'image_metric_inputs': 'saved_native_intensities_fixed_brain_roi'}
    result.update(extended_image_scores(warped, fixed, mask))
    result.update({f'prealigned_{key}': value for key, value in
                   extended_image_scores(prealigned, fixed, mask, result['image_metric_data_range']).items()
                   if key != 'image_metric_data_range'})
    result.update({'hd95': None, 'assd': None, 'prealigned_hd95': None, 'prealigned_assd': None,
                   'surface_distance_units': None})
    if fixed_labels is not None:
        if label_ids is None or warped_labels is None or prealigned_labels is None:
            raise ValueError('All three label arrays and label_ids are required for surface evaluation')
        spacing, units = surface_spacing(affine, spatial_units)
        result['surface_distance_units'] = units
        result.update(surface_scores(warped_labels, fixed_labels, label_ids, spacing, skip))
        result.update({f'prealigned_{key}': value for key, value in
                       surface_scores(prealigned_labels, fixed_labels, label_ids, spacing, skip).items()})
    elif warped_labels is not None or prealigned_labels is not None:
        raise ValueError('Fixed labels are required when moving labels are supplied')
    return result


def additional_metrics_protocol():
    return {
        'version': ADDITIONAL_METRICS_VERSION,
        'surface': '6-connected boundary voxel centers; physical Euclidean distances; no surfel-area weighting',
        'hd95': '95th percentile of the concatenated two directed surface-distance arrays, then foreground label macro mean',
        'assd': 'Mean of the concatenated two directed surface-distance arrays, then foreground label macro mean',
        'surface_units': 'Known NIfTI meter/mm/micron units converted to mm; unknown means native affine units of unknown scale',
        'empty_labels': 'Both empty: null, excluded. Only one empty: +inf, included in macro mean. Counts recorded. '
                        'With absent_labels=skip (set in the dataset manifest), labels absent from the moving or the fixed '
                        'input are null and excluded from Dice, HD95 and ASSD; they are listed in labels_skipped.',
        'image_inputs': 'Saved fixed, final warped and prealigned images in native intensity units; no independent renormalization',
        'image_region': 'Fixed brain mask for all image scores; SSIM windows may include adjacent background',
        'data_range': 'max(fixed[mask]) - min(fixed[mask]), shared by final and prealigned; zero range gives null SSIM/PSNR',
        'ssim': '3D Gaussian window, sigma=1.5 voxels, truncate=3.5 (11 voxels), population covariance, K1=0.01, K2=0.03, reflect padding; ROI mean of full SSIM map',
        'psnr': '10*log10(data_range**2 / MSE), MSE measured on saved native-intensity images in fixed brain ROI',
        'mae_raw_rmse_raw': 'Absolute and root mean squared error in saved native intensity units',
        'existing_mse_ncc': 'Unchanged: network-normalized inputs with original sampling convention; distinct from the new native-image metrics',
        'infinity': 'CSV and strict JSON encode infinity as +inf/-inf strings. Summaries include infinite and finite counts.',
        'prealigned': 'After the optional prealignment (ANTs rigid or deeds linearBCV affine), before learned deformation; same metric conventions as final',
    }
