import json

import torch
from torch import nn
from similarity_losses import similarity_term


MODEL_NAMES = ('UTSRMorph', 'UTSRMorph-Small', 'UTSRMorph-Large')
DEFAULT_LR = 0.0001


def default_config(variant):
    from baseline_variants import UTSR_CONFIGS
    from network import configs_UTSRMorph
    return getattr(configs_UTSRMorph, UTSR_CONFIGS[variant])()


def model_settings(variant, args):
    architecture = default_config(variant).to_dict()
    architecture.pop('img_size')
    # window_size is replaced by padded_shape/32 in baseline_train.py, like TransMorph's Swin windows.
    return dict(variant=variant, architecture=json.loads(json.dumps(architecture)))


def network_config(config):
    settings = default_config(config['variant'])
    architecture = config['architecture']
    if set(architecture) != set(settings.keys()) - {'img_size'}:
        raise ValueError('Checkpoint architecture fields do not match this UTSRMorph implementation')
    values = {name: tuple(value) if isinstance(settings[name], tuple) else value for name, value in architecture.items()}
    values['img_size'] = tuple(config['padded_shape'])
    return type(settings)(values)


class RegistrationModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        shape = config['padded_shape']
        if len(shape) != 3 or any(n < 32 or n % 32 for n in shape):
            raise ValueError('Model grid must have three dimensions, each a positive multiple of 32')
        from network.UTSRMorph import UTSRMorph
        self.network = UTSRMorph(network_config(config))

    def forward(self, moving, fixed):
        # The official model takes the moving and fixed images as two channels and returns (warped, flow).
        return self.network(torch.cat((moving, fixed), dim=1))


def make_optimizer(model, config):
    # Official training: Adam, weight decay 0, amsgrad.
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
