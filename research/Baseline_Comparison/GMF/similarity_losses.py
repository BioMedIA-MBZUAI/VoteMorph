"""Selectable image-similarity losses for the learned baselines (same definitions as VoteMorph model/losses.py).

`mse` reproduces the original baseline objective exactly (unmasked F.mse_loss). Every other option is weighted
by the target image's brain mask when one is supplied. All values are minimized.
"""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SIMILARITY_CHOICES = ('mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind')


def masked_mean(values, mask=None):
    if mask is None:
        return values.mean()
    weights = mask.to(values.dtype).expand_as(values)
    return (values * weights).sum() / weights.sum().clamp_min(1)


def first_derivative(value, axis):
    if value.shape[axis] < 2:
        raise ValueError('Spatial derivatives require at least two samples per axis')
    return torch.gradient(value, dim=(axis,), edge_order=1)[0]


def unit_range(image, mask=None):
    # Per-sample masked min-max scaling to [0, 1]; the range is detached so it acts as a fixed normalization.
    flat = image.flatten(1)
    keep = torch.ones_like(flat, dtype=torch.bool) if mask is None else mask.expand_as(image).flatten(1) > 0
    low = torch.where(keep, flat, flat.new_tensor(float('inf'))).amin(1).detach()
    high = torch.where(keep, flat, flat.new_tensor(float('-inf'))).amax(1).detach()
    low = torch.where(torch.isfinite(low), low, torch.zeros_like(low)).reshape(-1, *(1,) * (image.dim() - 1))
    high = torch.where(torch.isfinite(high), high, torch.ones_like(high)).reshape(-1, *(1,) * (image.dim() - 1))
    return ((image - low) / (high - low).clamp_min(1e-6)).clamp(0, 1)


class LNCC(torch.nn.Module):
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


class MutualInformation(torch.nn.Module):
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


class CCRE(torch.nn.Module):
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


class NormalizedGradientFields(torch.nn.Module):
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


class MIND(torch.nn.Module):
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


def similarity_settings(config):
    """Similarity options stored in a checkpoint config; configs written before this option default to MSE."""
    return (config.get('sim_loss', 'mse'), float(config.get('sim_alpha', 0.5)),
            int(config.get('lncc_window', 9)), float(config.get('sim_weight', 1.0)))


def image_similarity(warped, target, config, mask=None):
    """Unweighted similarity of `warped` to `target` (lower is better) under config['sim_loss']."""
    name, alpha, window, _ = similarity_settings(config)
    warped, target = warped.float(), target.float()
    if name == 'mse':
        return F.mse_loss(warped, target)
    if name in ('lncc', 'hybrid'):
        value = LNCC(window)(warped, target, mask)
        if name == 'lncc':
            return value
        return alpha * value + (1 - alpha) * masked_mean((warped - target).square(), mask)
    modules = {'mi': lambda: MutualInformation(), 'nmi': lambda: MutualInformation(normalized=True), 'ccre': CCRE,
               'ngf': NormalizedGradientFields, 'mind': MIND}
    if name not in modules:
        raise ValueError(f'Unknown similarity loss {name!r}; choose from {SIMILARITY_CHOICES}')
    return modules[name]()(warped, target, mask)


def similarity_term(warped, target, config, mask=None, image_sigma=None):
    """Weighted training similarity. Probabilistic models keep their MSE/image_sigma^2 likelihood for `mse`."""
    name, _, _, weight = similarity_settings(config)
    value = image_similarity(warped, target, config, mask)
    if image_sigma is not None and name == 'mse':
        value = value / image_sigma ** 2
    return weight * value
