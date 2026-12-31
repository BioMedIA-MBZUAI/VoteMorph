"""Training-time augmentation on the GPU (off by default; --augment turns it on).

The spatial part (flips and one small affine) is drawn once per pair and applied to both images, both masks and both
label maps, so the deformation the network has to find is the same deformation seen through a different pose.
The intensity part (gamma and a smooth bias field) is drawn independently for each image.
Random numbers come from the global torch generator of the device, which the checkpoints save and restore.
"""
import math

import torch
import torch.nn.functional as F

SPATIAL = ('fixed', 'moving', 'fixed_mask', 'moving_mask', 'fixed_labels', 'moving_labels')


def _affine_grid(shape, device, strength):
    """Sampling grid of a random rotation (up to 5 degrees per axis), scale (5%) and shift (2% of the field of view)."""
    angles = (torch.rand(3, device=device) * 2 - 1) * math.radians(5) * strength
    matrix = torch.eye(3, device=device)
    for axis in range(3):
        cos, sin = torch.cos(angles[axis]), torch.sin(angles[axis])
        first, second = [index for index in range(3) if index != axis]
        rotation = torch.eye(3, device=device)
        rotation[first, first], rotation[first, second] = cos, -sin
        rotation[second, first], rotation[second, second] = sin, cos
        matrix = rotation @ matrix
    matrix = matrix * (1 + (torch.rand(3, device=device) * 2 - 1) * 0.05 * strength)[None]
    shift = (torch.rand(3, 1, device=device) * 2 - 1) * 0.04 * strength
    theta = torch.cat((matrix, shift), 1)[None]
    return F.affine_grid(theta, (1, 1, *shape), align_corners=True)


def _intensity(image, mask, strength):
    """Gamma on the masked min-max range, then a smooth multiplicative bias field; the background stays zero."""
    inside = mask > 0
    if not bool(inside.any()):
        return image
    values = image[inside]
    low, high = values.min(), values.max()
    span = (high - low).clamp_min(1e-6)
    gamma = torch.exp((torch.rand((), device=image.device) * 2 - 1) * 0.3 * strength)
    adjusted = ((image - low) / span).clamp(0, 1).pow(gamma) * span + low
    coarse = torch.randn(1, 1, 4, 4, 4, device=image.device) * 0.1 * strength
    bias = torch.exp(F.interpolate(coarse, size=image.shape[2:], mode='trilinear', align_corners=True))
    return torch.where(inside, adjusted * bias, torch.zeros_like(image))


def augment_batch(batch, strength=1.0):
    """Return the batch with the augmentation applied; tensors that are not images, masks or labels are kept."""
    if batch['fixed'].shape[0] != 1:
        raise ValueError('Augmentation expects batch size 1')
    result = dict(batch)
    device, shape = batch['fixed'].device, batch['fixed'].shape[2:]
    flips = [axis + 2 for axis in range(3) if torch.rand((), device=device) < 0.5]
    grid = _affine_grid(shape, device, strength)
    for name in SPATIAL:
        if name not in batch:
            continue
        value = batch[name]
        if flips:
            value = torch.flip(value, flips)
        image = name in ('fixed', 'moving')
        moved = F.grid_sample(value.float(), grid, mode='bilinear' if image else 'nearest', padding_mode='zeros', align_corners=True)
        result[name] = moved if image else moved > 0.5 if value.dtype == torch.bool else moved.round().to(value.dtype)
    for role in ('fixed', 'moving'):
        mask = result[role + '_mask']
        result[role] = _intensity(result[role] * mask, mask, strength)
    return result
