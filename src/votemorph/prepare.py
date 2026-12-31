"""Bring an image onto the voxel grid a pretrained model was trained on."""
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform

from .api import _load, save_like
from .zoo import MODELS


def _reorient(image, axcodes):
    """Reorder and flip the axes of `image` so that they run along `axcodes`, e.g. ('L', 'P', 'S')."""
    from nibabel import orientations as orient
    transform = orient.ornt_transform(orient.io_orientation(image.affine), orient.axcodes2ornt(axcodes))
    return image.as_reoriented(transform)


def conform(image, model, order=1, reference=None, orientation=None):
    """Resample `image` to the model's voxel size and centre-crop or zero-pad it to the model's grid shape.

    The image is first reoriented to the axis order of the model's training data. With `reference` (an image already conformed),
    the output is sampled on exactly that grid instead, so a fixed and a moving image end up on one grid.
    order: 1 for images (trilinear), 0 for label maps and masks (nearest neighbour).
    No registration is done: the anatomy must already be roughly aligned between the two images.
    """
    image = _reorient(_load(image), orientation or MODELS[model].get("orientation", "RAS"))
    data = np.asarray(image.dataobj, dtype=np.float32)
    if reference is not None:
        reference = _load(reference)
        shape, target = reference.shape, reference.affine
    else:
        shape, spacing = MODELS[model]["grid"]
        source_spacing = np.linalg.norm(image.affine[:3, :3], axis=0)
        direction = image.affine[:3, :3] / source_spacing
        centre = image.affine @ np.append((np.asarray(image.shape) - 1) / 2, 1)
        target = np.eye(4)
        target[:3, :3] = direction * np.asarray(spacing)
        target[:3, 3] = centre[:3] - target[:3, :3] @ ((np.asarray(shape) - 1) / 2)
    matrix = np.linalg.inv(image.affine) @ target   # target voxel -> source voxel
    out = affine_transform(data, matrix[:3, :3], matrix[:3, 3], output_shape=tuple(shape), order=order, cval=0.0)
    return nib.Nifti1Image(out.astype(np.float32 if order else np.int16), target)


def affine_align(moving, fixed, labels=(), masks=()):
    """Affine registration of `moving` to `fixed` with ANTs (optional dependency `antspyx`).

    Returns the moving image, and any label maps or masks given, resampled on the fixed grid.
    """
    try:
        import ants
    except ImportError as error:
        raise ImportError("Affine alignment needs ANTs: pip install 'votemorph[prepare]'") from error
    fixed_image, moving_image = ants.image_read(str(fixed)), ants.image_read(str(moving))
    result = ants.registration(fixed=fixed_image, moving=moving_image, type_of_transform="Affine")
    extra = [ants.apply_transforms(fixed=fixed_image, moving=ants.image_read(str(path)), transformlist=result["fwdtransforms"],
                                   interpolator="nearestNeighbor") for path in (*labels, *masks)]
    return result["warpedmovout"], extra


def prepare_pair(fixed, moving, model, out, align=False):
    """Conform a fixed and a moving image to the grid of `model` and write them to `out`; returns the two paths."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fixed_c = conform(fixed, model)
    fixed_path = out / "fixed.nii.gz"
    save_like(np.asarray(fixed_c.dataobj), fixed_c, fixed_path)
    moving_path = out / "moving.nii.gz"
    if align:
        warped, _ = affine_align(moving, fixed_path)
        warped.to_filename(str(moving_path))
        moving_c = conform(moving_path, model, reference=fixed_c)
    else:
        moving_c = conform(moving, model, reference=fixed_c)
    save_like(np.asarray(moving_c.dataobj), fixed_c, moving_path)
    return fixed_path, moving_path
