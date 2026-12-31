import torch
from torch import nn
from torch.nn import functional as F
from similarity_losses import similarity_term

from models import networks
from models.configs import get_CycleMorph_config
from models.loss import gradientLoss


MODEL_NAME = 'CycleMorph'
DEFAULT_LR = 0.0002


def add_model_arguments(parser):
    parser.add_argument('--cycle-weight', type=float, default=0.1)
    parser.add_argument('--identity-weight', type=float, default=0.5)


def model_settings(args):
    if min(args.cycle_weight, args.identity_weight) < 0:
        raise ValueError('Cycle and identity weights must be nonnegative')
    defaults = get_CycleMorph_config()
    return dict(cycle_weight=args.cycle_weight, identity_weight=args.identity_weight,
                encoder_channels=list(defaults.encoder_nc), decoder_channels=list(defaults.decoder_nc),
                init_type=defaults.init_type, beta1=defaults.beta1)


class RegistrationModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.forward_net = networks.registUnetGenerator(2, config['encoder_channels'], config['decoder_channels'])
        self.backward_net = networks.registUnetGenerator(2, config['encoder_channels'], config['decoder_channels'])
        networks.init_weights(self.forward_net, config['init_type'])
        networks.init_weights(self.backward_net, config['init_type'])

    def forward(self, moving, fixed):
        return self.forward_net(torch.cat([moving, fixed], dim=1))


def make_optimizer(model, config):
    return torch.optim.Adam(model.parameters(), lr=config['lr'], betas=(config['beta1'], 0.999))


def training_loss(model, moving, fixed, config, masks=None):
    from registration_common import pad, crop
    source, target = pad(moving, config['padded_shape']), pad(fixed, config['padded_shape'])
    trim = lambda x: crop(x, config['native_shape'])
    fake_fixed, forward_flow = model.forward_net(torch.cat([source, target], dim=1))
    fake_moving, backward_flow = model.backward_net(torch.cat([target, source], dim=1))
    masks = masks or {}
    similarity = (similarity_term(trim(fake_fixed), fixed, config, masks.get('fixed'))
                  + similarity_term(trim(fake_moving), moving, config, masks.get('moving')))
    regularizer = gradientLoss('l2')
    regularization = regularizer(trim(forward_flow)) + regularizer(trim(backward_flow))
    recovered_moving, _ = model.backward_net(torch.cat([fake_fixed, fake_moving], dim=1))
    recovered_fixed, _ = model.forward_net(torch.cat([fake_moving, fake_fixed], dim=1))
    cycle = F.l1_loss(trim(recovered_moving), moving) + F.l1_loss(trim(recovered_fixed), fixed)
    identity_fixed, _ = model.forward_net(torch.cat([target, target], dim=1))
    identity_moving, _ = model.backward_net(torch.cat([source, source], dim=1))
    identity = F.mse_loss(trim(identity_fixed), fixed) + F.mse_loss(trim(identity_moving), moving)
    loss = similarity + config['smooth_weight'] * regularization + config['cycle_weight'] * cycle + config['identity_weight'] * identity
    return dict(loss=loss, similarity=similarity, regularization=regularization, cycle=cycle, identity=identity)
