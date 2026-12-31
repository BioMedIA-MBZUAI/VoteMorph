import torch
from torch import nn
from torch.nn import functional as F
from similarity_losses import similarity_term

from models import VoxelMorphMICCAI2019


MODEL_NAME = 'VoxelMorph-diff'
DEFAULT_LR = 0.0001


def add_model_arguments(parser):
    parser.add_argument('--image-sigma', type=float, default=0.01)
    parser.add_argument('--prior-lambda', type=float, default=10.0)
    parser.add_argument('--prior-lambda-mean', type=float, default=10.0)
    parser.add_argument('--integration-steps', type=int, default=7)


def model_settings(args):
    if args.image_sigma <= 0 or min(args.prior_lambda, args.prior_lambda_mean, args.integration_steps) < 0:
        raise ValueError('Image sigma must be positive; prior weights and integration steps must be nonnegative')
    return dict(image_sigma=args.image_sigma, prior_lambda=args.prior_lambda,
                prior_lambda_mean=args.prior_lambda_mean, integration_steps=args.integration_steps)


class RegistrationModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.network = VoxelMorphMICCAI2019(tuple(config['padded_shape']), image_sigma=config['image_sigma'],
                                          prior_lambda=config['prior_lambda'], prior_lambda_mean=config['prior_lambda_mean'])
        self.network.int_steps = config['integration_steps']

    def forward(self, moving, fixed):
        warped, sampling_map, normalized_displacement = self.network((moving, fixed))
        scale = normalized_displacement.new_tensor([(n - 1) / 2 for n in moving.shape[2:]]).view(1, 3, 1, 1, 1)
        return warped, normalized_displacement * scale


def make_optimizer(model, config):
    return torch.optim.Adam(model.parameters(), lr=config['lr'], amsgrad=True)


def training_loss(model, moving, fixed, config, masks=None):
    from registration_common import pad, crop
    warped, sampling_map, normalized_displacement = model.network((pad(moving, config['padded_shape']), pad(fixed, config['padded_shape'])))
    similarity = similarity_term(crop(warped, config['native_shape']), fixed, config, (masks or {}).get('fixed'),
                                 config['image_sigma'])
    regularization = model.network.scale_reg_loss()
    return dict(loss=similarity + regularization, similarity=similarity, regularization=regularization)
