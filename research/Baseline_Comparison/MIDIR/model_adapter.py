import torch
from torch import nn
from torch.nn import functional as F
from similarity_losses import similarity_term

import losses
from models import CubicBSplineNet


MODEL_NAME = 'MIDIR'
DEFAULT_LR = 0.0001


def add_model_arguments(parser):
    parser.add_argument('--control-spacing', type=int, nargs=3, default=[3, 3, 3])
    parser.add_argument('--integration-steps', type=int, default=7)


def model_settings(args):
    if any(n < 2 or n > 8 for n in args.control_spacing) or args.integration_steps < 0:
        raise ValueError('Control spacing must be between 2 and 8; integration steps must be nonnegative')
    return dict(control_spacing=args.control_spacing, integration_steps=args.integration_steps)


class RegistrationModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.network = CubicBSplineNet(ndim=3, img_size=tuple(config['padded_shape']), cps=tuple(config['control_spacing']))
        self.network.transform.svf_steps = config['integration_steps']

    def forward(self, moving, fixed):
        warped, velocity, displacement = self.network((moving, fixed))
        return warped, displacement


def make_optimizer(model, config):
    return torch.optim.Adam(model.parameters(), lr=config['lr'], amsgrad=True)


def training_loss(model, moving, fixed, config, masks=None):
    from registration_common import pad, crop
    warped, velocity, displacement = model.network((pad(moving, config['padded_shape']), pad(fixed, config['padded_shape'])))
    similarity = similarity_term(crop(warped, config['native_shape']), fixed, config, (masks or {}).get('fixed'))
    regularization = losses.Grad3d(penalty='l2')(crop(velocity, config['native_shape']), None)
    loss = similarity + config['smooth_weight'] * regularization
    return dict(loss=loss, similarity=similarity, regularization=regularization)
