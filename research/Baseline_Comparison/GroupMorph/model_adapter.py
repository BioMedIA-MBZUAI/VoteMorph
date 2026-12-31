import torch
from torch import nn
from similarity_losses import similarity_term


MODEL_NAMES = ('GroupMorph',)
DEFAULT_LR = 0.0001


def model_settings(variant, args):
    # Official train.py: GruopMorph(1, 8, imgshape, groups) with groups = (4, 2, 2) and --bs_ch 8. The channel
    # counts inside the network are written for 8 basic channels, so the width is not a free setting.
    return dict(basic_channels=8, groups=[4, 2, 2])


class RegistrationModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        shape = config['padded_shape']
        if len(shape) != 3 or any(n < 16 or n % 8 for n in shape):
            raise ValueError('GroupMorph needs a grid divisible by 8 (three pyramid levels)')
        if config['basic_channels'] != 8:
            raise ValueError('The official GroupMorph network is written for 8 basic channels')
        from network.Net import GruopMorph
        self.network = GruopMorph(1, config['basic_channels'], tuple(shape), tuple(config['groups']))
        self.smoothness = None

    def forward(self, moving, fixed):
        flow, warped, smoothness = self.network(moving, fixed)
        # The network's own regularizer: smoothloss of the field predicted at each of the four levels, summed.
        self.smoothness = smoothness
        return warped, flow


def make_optimizer(model, config):
    # Official train.py: torch.optim.Adam(model.parameters(), lr=lr).
    return torch.optim.Adam(model.parameters(), lr=config['lr'])


def training_loss(model, moving, fixed, config, masks=None):
    from registration_common import pad, crop
    warped, flow = model(pad(moving, config['padded_shape']), pad(fixed, config['padded_shape']))
    similarity = similarity_term(crop(warped, config['native_shape']), fixed, config, (masks or {}).get('fixed'))
    regularization = model.smoothness
    return dict(loss=similarity + config['smooth_weight'] * regularization, similarity=similarity, regularization=regularization)
