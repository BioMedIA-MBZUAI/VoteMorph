import torch
from torch import nn
from similarity_losses import similarity_term


MODEL_NAMES = ('ModeTv2', 'ModeTv2-Large', 'ModeTv2-diff', 'ModeTv2-diff-Large')
DEFAULT_LR = 0.0001


def model_settings(variant, args):
    # Small models: official train.py / train_diff.py, ModeTv2_model(img_size, head_dim=6, num_heads=[8,4,2,1,1],
    # channels=8//2, scale=1). Large models: paper Section 4 (32 first-layer channels, 12 dimensions per head,
    # heads 32, 16, 8, 4, 1). channels is the network's argument; its first layer has 2*channels channels.
    from baseline_variants import MODET_CONFIGS
    return dict(variant=variant, **MODET_CONFIGS[variant], qk_scale=1)


class RegistrationModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        shape = config['padded_shape']
        if len(shape) != 3 or any(n < 16 or n % 16 for n in shape):
            raise ValueError('ModeTv2 needs a grid divisible by 16 (four pooling levels)')
        if config['diffeomorphic']:
            from network.models_cuda_diff import ModeTv2_diff_model as network
        else:
            from network.models_cuda import ModeTv2_model as network
        self.network = network(tuple(shape), head_dim=config['head_dim'], num_heads=list(config['num_heads']),
                               channels=config['channels'], scale=config['qk_scale'])

    def forward(self, moving, fixed):
        return self.network(moving, fixed)


def make_optimizer(model, config):
    # Official train.py: Adam, weight decay 0, amsgrad.
    return torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=0, amsgrad=True)


def gradient_l2(flow):
    """Diffusion regularizer of the official losses.Grad3d(penalty='l2')."""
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
