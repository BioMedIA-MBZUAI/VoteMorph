import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from torch.utils.checkpoint import checkpoint


def voxel_grid(shape, device, dtype=torch.float32):
    axes = [torch.arange(n, device=device, dtype=dtype) for n in shape]
    return torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=0)


def node_grid(shape, stride, device):
    axes = [torch.arange(0, n, stride, device=device, dtype=torch.float32) for n in shape]
    return torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=-1).reshape(1, -1, 3)


def _normalized_grid(points, shape):
    scale = points.new_tensor([max(n - 1, 1) for n in shape])
    return (2 * points / scale - 1).flip(-1)


def sample_feats(features, positions, input_shape=None):
    shape = tuple(input_shape or features.shape[2:])
    with torch.autocast(features.device.type, enabled=False):
        grid = _normalized_grid(positions.float(), shape)[:, :, None, None]
        sampled = F.grid_sample(features.float(), grid, mode='bilinear',
                                padding_mode='border', align_corners=True)
    return sampled[:, :, :, 0, 0].transpose(1, 2).contiguous()


def warp_moving_with_dense_field(image, displacement, mode='bilinear', padding_mode='border'):
    if image.ndim != 5 or displacement.shape != (image.shape[0], 3, *image.shape[2:]):
        raise ValueError('Warp requires [B,C,I,J,K] and [B,3,I,J,K] on the same grid')
    with torch.autocast(image.device.type, enabled=False):
        field = displacement.float()
        positions = voxel_grid(image.shape[2:], image.device)[None] + field
        grid = _normalized_grid(positions.movedim(1, -1), image.shape[2:])
        return F.grid_sample(image.float(), grid, mode=mode,
                             padding_mode=padding_mode, align_corners=True)


def compose_displacements(first, second):
    """Return phi_second(phi_first(x)) - x for voxel-unit pull fields."""
    return first.float() + warp_moving_with_dense_field(second, first)


def integrate_svf(velocity, n_steps=7, use_checkpoint=False):
    """Approximate exp(v) - identity on the dense grid; zero steps returns v."""
    with torch.autocast(velocity.device.type, enabled=False):
        field = velocity.float() / (2 ** n_steps)
        for _ in range(n_steps):
            if use_checkpoint and torch.is_grad_enabled() and field.requires_grad:
                field = checkpoint(compose_displacements, field, field, use_reentrant=False)
            else:
                field = compose_displacements(field, field)
    return field


def vox_to_mm(points, affine):
    with torch.autocast(points.device.type, enabled=False):
        return torch.einsum('bij,bnj->bni', affine[:, :3, :3].float(), points.float()) + affine[:, None, :3, 3].float()


def mm_disp_to_vox_disp(vectors, affine):
    with torch.autocast(vectors.device.type, enabled=False):
        inverse = torch.linalg.inv(affine[:, :3, :3].float())
        return torch.einsum('bij,bnj->bni', inverse, vectors.float())


def nodes_to_ctrlgrid(vectors, positions, vol_shape, stride):
    """Reshape coefficients in node_grid order, with the last spatial index fastest.

    This assumes a complete regular lattice; it is not a scattered-data fit.
    """
    strides = (stride,) * 3 if isinstance(stride, int) else tuple(stride)
    control_shape = tuple(math.ceil(n / s) for n, s in zip(vol_shape, strides))
    if vectors.shape[1] != math.prod(control_shape):
        raise ValueError('Control spacing must match the complete regular node lattice')
    control = vectors.transpose(1, 2).reshape(vectors.shape[0], 3, *control_shape)
    return control, strides


def bspline_weights(t):
    return torch.stack(((1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4,
                        -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3), dim=-1) / 6


def _bspline_axis(control, length, step, axis):
    coordinate = torch.arange(length, device=control.device, dtype=control.dtype) / step
    cell = coordinate.floor().long()
    weights = bspline_weights(coordinate - cell)
    result = None
    for offset in range(4):
        indices = (cell - 1 + offset).clamp(0, control.shape[axis] - 1)
        view = [1] * control.ndim
        view[axis] = length
        term = control.index_select(axis, indices) * weights[:, offset].reshape(view)
        result = term if result is None else result + term
    return result


def dense_field_from_ctrlgrid_bspline(control, vol_shape, step):
    """Evaluate cubic B-spline coefficients with replicated boundary coefficients.

    Values retain their voxel units and generally are not interpolated exactly
    at control-node locations. No displacement scaling by stride is required.
    """
    with torch.autocast(control.device.type, enabled=False):
        field = control.float()
        for axis, length, spacing in zip((2, 3, 4), vol_shape, step):
            field = _bspline_axis(field, length, spacing, axis)
        return field


def dense_field_from_ctrlgrid_linear(control, vol_shape, step):
    """Trilinear interpolation of the node lattice: exact at the nodes, the last node replicated past the lattice.

    Each node influences 2 cells per axis (a cubic B-spline coefficient influences 4), so the field can follow
    node-to-node changes that the B-spline smooths away; it is continuous but its derivative jumps at the nodes.
    """
    with torch.autocast(control.device.type, enabled=False):
        field = control.float()
        for axis, length, spacing in zip((2, 3, 4), vol_shape, step):
            if spacing == 1 and field.shape[axis] == length:
                continue
            coordinate = torch.arange(length, device=field.device, dtype=field.dtype) / spacing
            cell = coordinate.floor().long().clamp(0, field.shape[axis] - 1)
            upper = (cell + 1).clamp(0, field.shape[axis] - 1)
            view = [1] * field.ndim
            view[axis] = length
            fraction = (coordinate - cell).reshape(view)
            field = field.index_select(axis, cell) * (1 - fraction) + field.index_select(axis, upper) * fraction
        return field


def invert_displacement(displacement, iterations=20):
    """Displacement V of the inverse map by fixed-point iteration: V(x) = -U(x + V(x)).

    Converges where U is a contraction (its gradient stays below one); 20 iterations reach well below 0.01 voxel on
    smooth fields. On trained brain fields with strong local expansion it diverges locally (8% folded voxels on OASIS),
    so symmetric inference does not use it: the SVF models have an exact inverse built from their stage velocities
    (VoteMorphBase.inverse_displacement). Kept as a utility for smooth fields.
    """
    with torch.autocast(displacement.device.type, enabled=False):
        field = displacement.float()
        inverse = -field
        for _ in range(iterations):
            inverse = -warp_moving_with_dense_field(field, inverse)
        return inverse


def _rbf_block(vectors, indices, weights):
    return (vectors[:, indices] * weights[None, :, :, None]).sum(dim=2)


def dense_field_from_nodes_rbf(positions, vectors, vol_shape, k=16, sigma=6.0,
                               chunk_size=8192, use_checkpoint=False):
    """Blend K nearest values with normalized Gaussian weights in voxel space.

    This is not a fitted RBF interpolant. Neighbor-set changes can introduce
    spatial jumps, so smoothness required for diffeomorphic flows is not ensured.
    """
    if positions.shape[0] != 1 and not torch.equal(positions, positions[:1].expand_as(positions)):
        raise ValueError('RBF interpolation requires a common voxel lattice across the batch')
    points = positions[0].detach().float().cpu().numpy()
    tree = cKDTree(points)
    k = min(k, len(points))
    blocks = []
    for start in range(0, math.prod(vol_shape), chunk_size):
        stop = min(start + chunk_size, math.prod(vol_shape))
        query = np.stack(np.unravel_index(np.arange(start, stop), vol_shape), axis=-1)
        distance, indices = tree.query(query, k=k, workers=1)
        distance = np.asarray(distance).reshape(-1, k)
        indices = torch.as_tensor(np.asarray(indices).reshape(-1, k), device=vectors.device, dtype=torch.long)
        logits = -torch.as_tensor(distance ** 2, device=vectors.device, dtype=torch.float32) / (2 * sigma ** 2)
        weights = logits.softmax(-1)
        if use_checkpoint and torch.is_grad_enabled():
            values = checkpoint(_rbf_block, vectors.float(), indices, weights, use_reentrant=False)
        else:
            values = _rbf_block(vectors.float(), indices, weights)
        blocks.append(values)
    return torch.cat(blocks, dim=1).transpose(1, 2).reshape(vectors.shape[0], 3, *vol_shape)


def first_derivative(value, axis):
    if value.shape[axis] < 2:
        raise ValueError('Spatial derivatives require at least two samples per axis')
    return torch.gradient(value, dim=(axis,), edge_order=1)[0]


def jacobian_determinant(displacement):
    with torch.autocast(displacement.device.type, enabled=False):
        u = displacement.float()
        rows = [[first_derivative(u[:, component], axis + 1) + float(component == axis)
                 for axis in range(3)] for component in range(3)]
        a, b, c = rows
        return a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])


def warp_one_hot_with_dense_field(image, field):
    return warp_moving_with_dense_field(image, field, padding_mode='zeros')


def cell_jacobian_penalty(displacement, margin=0.0):
    from ..cell_geometry import TETRAHEDRA, corner_slices, determinant_columns
    field = displacement.float().movedim(1, 0)
    result = field.new_zeros(())
    for vertices, sign in TETRAHEDRA:
        origin = field[(slice(None), slice(None), *corner_slices(vertices[0]))]
        columns = [field[(slice(None), slice(None), *corner_slices(vertex))] - origin +
                   field.new_tensor(vertex).reshape(3, 1, 1, 1, 1) for vertex in vertices[1:]]
        determinant = sign * determinant_columns(*columns)
        result = result + torch.relu(margin - determinant).square().mean()
    return result / 6
