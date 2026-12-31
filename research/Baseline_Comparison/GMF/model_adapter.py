import torch
from torch import nn
from similarity_losses import similarity_term


MODEL_NAMES = ('GMF',)
DEFAULT_LR = 0.0001


def model_settings(variant, args):
    # The paper gives no channel widths; ModeTv2's (first level 2c = 8, doubling to 32c = 128) are used because GMF's
    # encoder layout (Fig. 2a), five levels and field fusion (Eq. 10) are ModeTv2's. Kernel sizes and ratios: Sec. 3.2-3.3.
    return dict(variant=variant, channels=4, levels=5, spatial_kernel=7, gdlam_rate=4, shuffle_groups=4,
                gdlam_kernel=7)


class RegistrationModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        shape = config['padded_shape']
        factor = 2 ** (config['levels'] - 1)
        if len(shape) != 3 or any(n < 2 * factor or n % factor for n in shape):
            raise ValueError(f'GMF needs a grid divisible by {factor} ({config["levels"] - 1} pooling levels)')
        from network.gmf import GMF
        self.network = GMF(1, config['channels'], config['levels'], config['spatial_kernel'], config['gdlam_rate'],
                           config['shuffle_groups'], config['gdlam_kernel'])

    def forward(self, moving, fixed):
        return self.network(moving, fixed)


def make_optimizer(model, config):
    # Paper Sec. 4.3: Adam, initial learning rate 1e-4.
    return torch.optim.Adam(model.parameters(), lr=config['lr'])


def gradient_l2(flow):
    """Eq. (12): squared forward differences of the field, averaged over voxels and axes (as ModeTv2's Grad3d l2)."""
    dy = flow[:, :, 1:, :, :] - flow[:, :, :-1, :, :]
    dx = flow[:, :, :, 1:, :] - flow[:, :, :, :-1, :]
    dz = flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1]
    return ((dx * dx).mean() + (dy * dy).mean() + (dz * dz).mean()) / 3.0


def training_loss(model, moving, fixed, config, masks=None):
    from registration_common import pad, crop
    warped, flow = model(pad(moving, config['padded_shape']), pad(fixed, config['padded_shape']))
    warped, flow = crop(warped, config['native_shape']), crop(flow, config['native_shape'])
    similarity = similarity_term(warped, fixed, config, (masks or {}).get('fixed'))
    regularization = gradient_l2(flow)
    return dict(loss=similarity + config['smooth_weight'] * regularization, similarity=similarity, regularization=regularization)
