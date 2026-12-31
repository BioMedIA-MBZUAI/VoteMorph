import json

import torch
from torch import nn
from similarity_losses import similarity_term


MODEL_NAMES = ('TransMatch',)
DEFAULT_LR = 0.0004


def default_config():
    from network import configs_TransMatch
    return configs_TransMatch.get_TransMatch_LPBA40_config()


def model_settings(variant, args):
    architecture = default_config().to_dict()
    architecture.pop('img_size')
    # window_size is replaced by padded_shape/32 in baseline_train.py: the paper's 5x6x7 is 160x192x224 / 32, and the
    # official LPBA40 (5, 6, 5) and SR-REG (6, 7, 6) configs are 160x192x160 / 32 and 192x224x192 / 32.
    return dict(variant=variant, architecture=json.loads(json.dumps(architecture)))


def network_config(config):
    settings = default_config()
    architecture = config['architecture']
    if set(architecture) != set(settings.keys()) - {'img_size'}:
        raise ValueError('Checkpoint architecture fields do not match this TransMatch implementation')
    for name, value in architecture.items():
        settings[name] = tuple(value) if isinstance(settings[name], tuple) else value
    settings.img_size = tuple(config['padded_shape'])
    return settings


class RegistrationModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        shape = config['padded_shape']
        if len(shape) != 3 or any(n < 32 or n % 32 for n in shape):
            raise ValueError('Model grid must have three dimensions, each a positive multiple of 32')
        from network.TransMatch import TransMatch
        self.network = TransMatch(None, network_config(config))

    def forward(self, moving, fixed):
        # The official model takes (moving, fixed) and returns only the displacement in voxels (Train.py warps its first
        # argument with it). The framework's warp is used: the official STN normalises with (n-1) but samples with
        # align_corners=False, half a voxel off from the field it is given.
        from baseline_runtime import warp_tensor
        flow = self.network(moving, fixed)
        return warp_tensor(moving, flow), flow


def make_optimizer(model, config):
    # Official Train.py: Adam(net.parameters(), lr=args.lr, weight_decay=0, amsgrad=True), lr 4e-4 (paper and utils/config.py).
    return torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=0, amsgrad=True)


def gradient_l2(flow):
    """Regularizer of the official utils/losses.gradient_loss(penalty='l2')."""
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
