from functools import partial

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from configuration_data import LossConfig, base_stage
from .utils import (first_derivative, jacobian_determinant, warp_moving_with_dense_field,
                    compose_displacements, cell_jacobian_penalty, voxel_grid, integrate_svf)


def masked_mean(values, mask=None):
    if mask is None:
        return values.mean()
    weights = mask.to(values.dtype).expand_as(values)
    return (values * weights).sum() / weights.sum().clamp_min(1)


class LNCC(nn.Module):
    def __init__(self, win=9, eps=1e-5):
        super().__init__()
        self.win = (win,) * 3 if isinstance(win, int) else tuple(win)
        self.eps = eps

    def _sum(self, value):
        for axis, width in enumerate(self.win):
            shape = [1, 1, 1]
            shape[axis] = width
            kernel = value.new_ones((1, 1, *shape))
            padding = tuple(size // 2 for size in shape)
            value = F.conv3d(value, kernel, padding=padding)
        return value

    def forward(self, moving, fixed, mask=None):
        weights = torch.ones_like(fixed) if mask is None else mask.float()
        count = self._sum(weights).clamp_min(1)
        mean_m = self._sum(moving * weights) / count
        mean_f = self._sum(fixed * weights) / count
        var_m = (self._sum(moving.square() * weights) / count - mean_m.square()).clamp_min(0)
        var_f = (self._sum(fixed.square() * weights) / count - mean_f.square()).clamp_min(0)
        covariance = self._sum(moving * fixed * weights) / count - mean_m * mean_f
        score = covariance.square() / (var_m * var_f + self.eps)
        return -masked_mean(score.clamp(0, 1), mask)


class MultiWindowLNCC(nn.Module):
    """Equal-weight mean of LNCC at several window sizes: large windows are stable, small ones follow thin structures."""

    def __init__(self, windows, eps=1e-5):
        super().__init__()
        self.scales = nn.ModuleList([LNCC(window, eps) for window in windows])

    def forward(self, moving, fixed, mask=None):
        return sum(scale(moving, fixed, mask) for scale in self.scales) / len(self.scales)


def unit_range(image, mask=None):
    # Per-sample masked min-max scaling to [0, 1]; the range is detached so it acts as a fixed normalization.
    flat = image.flatten(1)
    keep = torch.ones_like(flat, dtype=torch.bool) if mask is None else mask.expand_as(image).flatten(1) > 0
    low = torch.where(keep, flat, flat.new_tensor(float('inf'))).amin(1).detach()
    high = torch.where(keep, flat, flat.new_tensor(float('-inf'))).amax(1).detach()
    low = torch.where(torch.isfinite(low), low, torch.zeros_like(low)).reshape(-1, *(1,) * (image.dim() - 1))
    high = torch.where(torch.isfinite(high), high, torch.ones_like(high)).reshape(-1, *(1,) * (image.dim() - 1))
    return ((image - low) / (high - low).clamp_min(1e-6)).clamp(0, 1)


def _joint_block(moving, fixed, weights, centers, sigma):
    window_m = torch.exp(-0.5 * ((moving[..., None] - centers) / sigma).square()) * weights[..., None]
    window_f = torch.exp(-0.5 * ((fixed[..., None] - centers) / sigma).square())
    return torch.einsum('bni,bnj->bij', window_m, window_f)


def joint_histogram(moving, fixed, mask=None, bins=32, chunk=2 ** 18):
    """Gaussian Parzen-window joint histogram p(moving, fixed) of shape (B, bins, bins), summing to one."""
    moving, fixed = unit_range(moving, mask), unit_range(fixed, mask)
    weights = torch.ones_like(fixed) if mask is None else mask.to(fixed.dtype).expand_as(fixed)
    moving, fixed, weights = moving.flatten(1), fixed.flatten(1), weights.flatten(1)
    centers = torch.linspace(0, 1, bins, device=moving.device, dtype=moving.dtype)
    sigma = 0.5 / (bins - 1)
    joint = moving.new_zeros(moving.shape[0], bins, bins)
    for start in range(0, moving.shape[1], chunk):
        part = (moving[:, start:start + chunk], fixed[:, start:start + chunk], weights[:, start:start + chunk], centers, sigma)
        if torch.is_grad_enabled() and moving.requires_grad:
            joint = joint + checkpoint(_joint_block, *part, use_reentrant=False)
        else:
            joint = joint + _joint_block(*part)
    return joint / joint.sum((1, 2), keepdim=True).clamp_min(1e-12)


def _entropy(p, dims):
    return -(p * torch.log(p.clamp_min(1e-12))).sum(dims)


class MutualInformation(nn.Module):
    """Negative (normalized) mutual information from a differentiable Parzen joint histogram."""

    def __init__(self, bins=32, normalized=False):
        super().__init__()
        self.bins = bins
        self.normalized = normalized

    def forward(self, moving, fixed, mask=None):
        joint = joint_histogram(moving, fixed, mask, self.bins)
        h_m, h_f, h_joint = _entropy(joint.sum(2), 1), _entropy(joint.sum(1), 1), _entropy(joint, (1, 2))
        if self.normalized:
            return -((h_m + h_f) / h_joint.clamp_min(1e-12)).mean()
        return -(h_m + h_f - h_joint).mean()


class CCRE(nn.Module):
    """Negative cross-cumulative residual entropy (Wang et al., 2005) of the warped moving given the fixed image."""

    def __init__(self, bins=32):
        super().__init__()
        self.bins = bins

    def forward(self, moving, fixed, mask=None):
        joint = joint_histogram(moving, fixed, mask, self.bins)
        # P(moving > lambda, fixed = u): reverse cumulative sum over the moving-intensity axis.
        survival_joint = joint.flip(1).cumsum(1).flip(1)
        survival = survival_joint.sum(2, keepdim=True)
        marginal_f = joint.sum(1, keepdim=True)
        ratio = survival_joint.clamp_min(1e-12) / (survival * marginal_f).clamp_min(1e-12)
        score = (survival_joint * torch.log(ratio)).sum((1, 2)) / (self.bins - 1)
        return -score.mean()


class NormalizedGradientFields(nn.Module):
    """Gradient-orientation similarity (normalized gradient fields): 1 - cos^2 of the angle between gradients."""

    def __init__(self, eps=1e-2):
        super().__init__()
        self.eps = eps

    def forward(self, moving, fixed, mask=None):
        moving, fixed = unit_range(moving, mask), unit_range(fixed, mask)
        grad_m = [first_derivative(moving, axis) for axis in (2, 3, 4)]
        grad_f = [first_derivative(fixed, axis) for axis in (2, 3, 4)]
        dot = sum(a * b for a, b in zip(grad_m, grad_f))
        norm_m = sum(a.square() for a in grad_m) + self.eps ** 2
        norm_f = sum(b.square() for b in grad_f) + self.eps ** 2
        return masked_mean(1 - dot.square() / (norm_m * norm_f), mask)


class MIND(nn.Module):
    """MIND-SSC descriptor (Heinrich et al., 2013) with a mean-squared descriptor difference."""

    def __init__(self, radius=1, dilation=2, eps=1e-6):
        super().__init__()
        self.radius = radius
        self.dilation = dilation
        self.eps = eps
        six = [(0, 1, 1), (1, 1, 0), (1, 0, 1), (1, 1, 2), (2, 1, 1), (1, 2, 1)]
        pairs = [(six[i], six[j]) for i in range(6) for j in range(i + 1, 6)
                 if sum((a - b) ** 2 for a, b in zip(six[i], six[j])) == 2]
        self.pairs = [tuple((c - 1) * dilation for c in point) for pair in pairs for point in pair]

    def _shift(self, image, offset):
        d = self.dilation
        padded = F.pad(image, (d, d, d, d, d, d), mode='replicate')
        x, y, z = (d + o for o in offset)
        return padded[:, :, x:x + image.shape[2], y:y + image.shape[3], z:z + image.shape[4]]

    def descriptor(self, image):
        distances = []
        for first, second in zip(self.pairs[0::2], self.pairs[1::2]):
            difference = (self._shift(image, first) - self._shift(image, second)).square()
            distances.append(F.avg_pool3d(F.pad(difference, (self.radius,) * 6, mode='replicate'),
                                          2 * self.radius + 1, stride=1))
        distances = torch.cat(distances, 1)
        distances = distances - distances.amin(1, keepdim=True)
        variance = distances.mean(1, keepdim=True)
        variance = variance.clamp(variance.mean() * 1e-3, variance.mean() * 1e3) + self.eps
        mind = torch.exp(-distances / variance)
        return mind / mind.amax(1, keepdim=True)

    def forward(self, moving, fixed, mask=None):
        moving, fixed = unit_range(moving, mask), unit_range(fixed, mask)
        return masked_mean((self.descriptor(moving) - self.descriptor(fixed)).square(), mask)


def diffusion_energy(field):
    return sum(first_derivative(field, axis).square().mean() for axis in (2, 3, 4)) / 3


def bending_energy(field):
    result = field.new_zeros(())
    for axis in (2, 3, 4):
        derivative = first_derivative(field, axis)
        result = result + first_derivative(derivative, axis).square().mean()
        for other in range(axis + 1, 5):
            result = result + 2 * first_derivative(derivative, other).square().mean()
    return result


def jacobian_penalty(field, eps=0.0):
    return torch.relu(eps - jacobian_determinant(field)).square().mean()


def _dice_block(field, moving_labels, fixed_labels, classes):
    channels = classes.reshape(1, -1, 1, 1, 1)
    moving = (moving_labels == channels).float()
    fixed = (fixed_labels == channels).float()
    warped = warp_moving_with_dense_field(moving, field, padding_mode='zeros').clamp(0, 1)
    axes = (2, 3, 4)
    intersection = (warped * fixed).sum(axes)
    denominator = warped.sum(axes) + fixed.sum(axes)
    present = denominator > 0
    dice = (2 * intersection + 1e-6) / (denominator + 1e-6)
    return (dice * present).sum(1), present.sum(1)


def warped_dice_loss(field, moving_labels, fixed_labels, num_classes, chunk_size=4, use_checkpoint=True):
    if num_classes <= 1:
        raise ValueError('Dice supervision needs at least one foreground class')
    scores = field.new_zeros(field.shape[0])
    counts = field.new_zeros(field.shape[0])
    for start in range(1, num_classes, chunk_size):
        classes = torch.arange(start, min(start + chunk_size, num_classes), device=field.device)
        arguments = (field, moving_labels, fixed_labels, classes)
        if use_checkpoint and torch.is_grad_enabled() and field.requires_grad:
            score, count = checkpoint(_dice_block, *arguments, use_reentrant=False)
        else:
            score, count = _dice_block(*arguments)
        scores = scores + score
        counts = counts + count
    valid = counts > 0
    loss = 1 - scores / counts.clamp_min(1)
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def physical_energy(field, affine, bending=False):
    basis = affine[:, :3, :3].float()
    inverse = torch.linalg.inv(basis)
    physical = torch.einsum('bij,bjxyz->bixyz', basis, field.float())
    def derivative(value, direction):
        return sum(inverse[:, index, direction].reshape(-1, 1, 1, 1, 1) * first_derivative(value, index + 2)
                   for index in range(3))
    energy = field.new_zeros(())
    for axis in range(3):
        first = derivative(physical, axis)
        if bending:
            energy = energy + derivative(first, axis).square().mean()
            for other in range(axis + 1, 3):
                energy = energy + 2 * derivative(first, other).square().mean()
        else:
            energy = energy + first.square().mean() / 3
    return energy


def inverse_consistency(forward, reverse, mode='displacement', border=2):
    shape = forward.shape[2:]
    if any(n <= 2 * border + 1 for n in shape):
        raise ValueError('inverse_border leaves too few interior samples')
    grid = voxel_grid(shape, forward.device)[None]
    result = forward.new_zeros(())
    crop = (slice(None), slice(None), *(slice(border, -border) if border else slice(None) for _ in shape))
    for first, second in ((forward, reverse), (reverse, forward)):
        residual = compose_displacements(first, second)
        locations = grid + first
        upper = first.new_tensor(shape).reshape(1, 3, 1, 1, 1) - 1
        valid = ((locations >= 0) & (locations <= upper)).all(1, keepdim=True).float()
        if mode == 'gradient':
            valid = 1 - F.max_pool3d(1 - valid, 3, stride=1, padding=1)
            values = sum(first_derivative(residual, axis).square() for axis in (2, 3, 4)) / 3
        else:
            values = residual.square()
        if not bool(valid[crop].any()):
            raise FloatingPointError('No valid interior points for inverse consistency')
        result = result + masked_mean(values[crop], valid[crop]) / 2
    return result


class RegistrationLoss(nn.Module):
    names = ('sim', 'aux_sim', 'diff', 'bend', 'jac', 'cell_jac', 'cap', 'dice', 'inverse', 'sym')

    def __init__(self, config, num_classes, model):
        """model: the ModelConfig (or its dict) whose stages are supervised; a bare model name means its default stages."""
        super().__init__()
        from configuration_data import ModelConfig
        self.config = config if isinstance(config, LossConfig) else LossConfig(**config)
        self.num_classes = num_classes
        model = ModelConfig(model=model) if isinstance(model, str) else ModelConfig(**model) if isinstance(model, dict) else model
        self.stage_names = model.stage_names
        self.svf_steps = model.svf_steps
        c = self.config
        if c.lam_sym and not model.model.endswith('_svf'):
            raise ValueError('lam_sym needs an SVF model: a displacement field has no exact inverse')
        if c.lam_dice:
            active = self.dice_stages()
            if not active or sum(weight for _, weight in active) <= 0:
                raise ValueError('Dice needs positive weights for stages present in this model')
        # Per-stage multipliers on the diffusion/bending energies, looked up by stage name so that models with fewer
        # stages use the entries of the stages they have. None keeps the plain stage mean bit for bit.
        by_name = c.stage_weights()
        multipliers = [by_name[base_stage(name)] for name in self.stage_names]
        self.stage_multipliers = None if all(weight == 1 for weight in multipliers) else multipliers
        windows = c.similarity_windows()
        self.lncc = LNCC(windows[0]) if len(windows) == 1 else MultiWindowLNCC(windows)
        self.modality_similarity = {'mi': MutualInformation(), 'nmi': MutualInformation(normalized=True), 'ccre': CCRE(),
                                    'ngf': NormalizedGradientFields(), 'mind': MIND()}.get(c.sim_loss)

    def dice_stages(self):
        c = self.config
        names = self.stage_names if c.dice_loss == 'hybrid' else [self.stage_names[-1]] if c.dice_loss == 'final' else [c.dice_loss]
        if any(name not in self.stage_names for name in names):
            raise ValueError(f'Dice stage {c.dice_loss} is absent from {self.stage_names}')
        weight = lambda name: getattr(c, 'dice_w_' + base_stage(name), c.dice_w_coarse)   # coarsest shares the coarse weight
        return [(self.stage_names.index(name), weight(name)) for name in names if weight(name) > 0]

    def _calculate(self, function, *arguments):
        if self.config.checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(function, *arguments, use_reentrant=False)
        return function(*arguments)

    def _similarity(self, moving, fixed, mask):
        c = self.config
        value = moving.new_zeros(())
        if self.modality_similarity is not None:
            return self.modality_similarity(moving, fixed, mask)
        if c.sim_loss in ('lncc', 'hybrid'):
            value = self.lncc(moving, fixed, mask) * (c.sim_alpha if c.sim_loss == 'hybrid' else 1)
        if c.sim_loss in ('mse', 'hybrid'):
            value = value + masked_mean((moving - fixed).square(), mask) * (1 - c.sim_alpha if c.sim_loss == 'hybrid' else 1)
        return value

    def _auxiliary(self, field, moving, fixed, mask):
        size = tuple(max(2, n // self.config.aux_sim_scale) for n in moving.shape[2:])
        full_shape = field.shape[2:]
        vectors = F.interpolate(field, size=size, mode='trilinear', align_corners=True)
        scale = field.new_tensor([(new - 1) / (old - 1) for new, old in zip(size, full_shape)])
        vectors = vectors * scale.reshape(1, 3, 1, 1, 1)
        moving = F.interpolate(moving, size=size, mode='trilinear', align_corners=True)
        fixed = F.interpolate(fixed, size=size, mode='trilinear', align_corners=True)
        mask = F.interpolate(mask.float(), size=size, mode='nearest') if mask is not None else None
        return self._similarity(warp_moving_with_dense_field(moving, vectors), fixed, mask)

    def _symmetric(self, fixed, moving, mask, *velocities):
        """Similarity of the fixed image warped by the inverse map to the moving image.

        The prediction is exp(v_1) o ... o exp(v_S), so its inverse is exp(-v_S) o ... o exp(-v_1), composed here as in
        VoteMorphBase.inverse_displacement. It reuses the velocities of the forward pass: no second model forward.
        """
        inverse = None
        for velocity in velocities:
            stage = integrate_svf(-velocity, self.svf_steps)
            inverse = stage if inverse is None else compose_displacements(inverse, stage)
        return self._similarity(warp_moving_with_dense_field(fixed, inverse), moving, mask)

    def forward(self, output, batch, reverse_output=None):
        c = self.config
        with torch.autocast(output['U_dense'].device.type, enabled=False):
            zero = output['U_dense'].new_zeros(())
            terms = {name: zero for name in self.names}
            mask = batch['fixed_mask'] if c.mask_similarity else None
            stages = output['stage_displacements']
            if c.lam_sim:
                terms['sim'] = self._calculate(self._similarity, output['Im_warp'].float(), batch['fixed'].float(), mask)
            if c.lam_aux_sim and len(stages) > 1:   # one-stage models have no intermediate field
                terms['aux_sim'] = sum(self._calculate(self._auxiliary, field, batch['moving'].float(), batch['fixed'].float(), mask)
                                       for field in stages[:-1]) / (len(stages) - 1)
            fields = output['regularization_fields']
            for name, standard, bending in (('diff', diffusion_energy, False), ('bend', bending_energy, True)):
                if getattr(c, 'lam_' + name):
                    if c.physical_regularization:
                        if 'affine' not in batch:
                            raise ValueError('Physical regularization needs the fixed affine')
                        energies = [self._calculate(partial(physical_energy, bending=bending), field, batch['affine'])
                                    for field in fields]
                    else:
                        energies = [self._calculate(standard, field) for field in fields]
                    if self.stage_multipliers is not None:
                        energies = [weight * energy for weight, energy in zip(self.stage_multipliers, energies)]
                    terms[name] = sum(energies) / len(fields)
            jac_fields = stages if c.jac_loss == 'all' else stages[-1:]
            if c.lam_jac:
                terms['jac'] = sum(self._calculate(partial(jacobian_penalty, eps=c.jac_margin), field)
                                   for field in jac_fields) / len(jac_fields)
            if c.lam_cell_jac:
                terms['cell_jac'] = sum(self._calculate(partial(cell_jacobian_penalty, margin=c.jac_margin), field)
                                        for field in jac_fields) / len(jac_fields)
            if c.lam_cap:
                terms['cap'] = output['capacity']
            if c.lam_dice:
                if 'moving_labels' not in batch or 'fixed_labels' not in batch:
                    raise ValueError('Dice supervision requires both segmentations')
                weighted = self.dice_stages()
                terms['dice'] = sum(weight * warped_dice_loss(stages[index], batch['moving_labels'], batch['fixed_labels'],
                                                             self.num_classes, c.dice_chunk, c.checkpoint and self.training)
                                    for index, weight in weighted) / sum(weight for _, weight in weighted)
            if c.lam_inverse:
                if reverse_output is None:
                    raise ValueError('Inverse consistency requires a reverse model prediction')
                terms['inverse'] = self._calculate(partial(inverse_consistency, mode=c.inverse_mode, border=c.inverse_border),
                                                   output['U_dense'], reverse_output['U_dense'])
            if c.lam_sym:
                velocities = [output[name + '_velocity'].float() for name in output['stage_names']]
                terms['sym'] = self._calculate(partial(self._symmetric, batch['fixed'].float(), batch['moving'].float(),
                                                       batch['moving_mask'] if c.mask_similarity else None), *velocities)
            terms['total'] = sum(getattr(c, 'lam_' + name) * value for name, value in terms.items())
            return terms
