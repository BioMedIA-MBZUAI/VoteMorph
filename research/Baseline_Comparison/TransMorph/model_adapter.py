import json

import torch
from torch import nn
from torch.nn import functional as F
from similarity_losses import similarity_term

import losses


MODEL_NAMES = ('TransMorph', 'TransMorph_diff', 'TransMorph_bspl')
DEFAULT_LR = 0.0001


def default_config(model_name):
    if model_name == 'TransMorph':
        from models.configs_TransMorph import get_3DTransMorph_config
        return get_3DTransMorph_config()
    if model_name == 'TransMorph_diff':
        from models.configs_TransMorph_diff import get_TransMorphDiff_config
        return get_TransMorphDiff_config()
    if model_name == 'TransMorph_bspl':
        from models.configs_TransMorph_bspl import get_TransMorphBspl_config
        return get_TransMorphBspl_config()
    raise ValueError(f'Unknown model: {model_name}')


def add_model_arguments(parser, model_name):
    if model_name != 'TransMorph':
        parser.add_argument('--integration-steps', type=int, default=7)
    if model_name == 'TransMorph_diff':
        config = default_config(model_name)
        parser.add_argument('--image-sigma', type=float, default=config.image_sigma)
        parser.add_argument('--prior-lambda', type=float, default=config.prior_lambda)
        parser.add_argument('--prior-lambda-mean', type=float, default=config.prior_lambda_mean)
    elif model_name == 'TransMorph_bspl':
        parser.add_argument('--control-spacing', type=int, nargs=3, default=list(default_config(model_name).cps))


def model_settings(model_name, args=None):
    settings = default_config(model_name).to_dict()
    steps = 7
    if args is not None:
        if model_name != 'TransMorph':
            steps = args.integration_steps
        if model_name == 'TransMorph_diff':
            settings['image_sigma'] = args.image_sigma
            settings['prior_lambda'] = args.prior_lambda
            settings['prior_lambda_mean'] = args.prior_lambda_mean
        elif model_name == 'TransMorph_bspl':
            settings['cps'] = tuple(args.control_spacing)
    if steps < 0:
        raise ValueError('Integration steps must be nonnegative')
    if model_name == 'TransMorph_diff' and (settings['image_sigma'] <= 0 or min(settings['prior_lambda'], settings['prior_lambda_mean']) < 0):
        raise ValueError('Image sigma must be positive and prior weights nonnegative')
    if model_name == 'TransMorph_bspl' and any(s < 2 or s > 8 for s in settings['cps']):
        raise ValueError('Control point spacing must be between 2 and 8 on each axis')
    architecture = settings
    architecture.pop('img_size')
    result = dict(architecture=json.loads(json.dumps(architecture)))
    if model_name != 'TransMorph':
        result['integration_steps'] = steps
    return result


def network_config(config):
    settings = default_config(config['model'])
    architecture = config['architecture']
    if set(architecture) != set(settings.keys()) - {'img_size'}:
        raise ValueError('Checkpoint architecture fields do not match this model implementation')
    values = {name: tuple(value) if isinstance(settings[name], tuple) else value
              for name, value in architecture.items()}
    values['img_size'] = tuple(config['padded_shape'])
    return type(settings)(values)


class RegistrationModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model_name = config['model']
        shape = config['padded_shape']
        if len(shape) != 3 or any(n < 32 or n % 32 for n in shape):
            raise ValueError('Model grid must have three dimensions, each a positive multiple of 32')
        settings = network_config(config)
        if self.model_name == 'TransMorph':
            from models.TransMorph import TransMorph
            self.network = TransMorph(settings)
        elif self.model_name == 'TransMorph_diff':
            from models.TransMorph_diff import TransMorphDiff
            self.network = TransMorphDiff(settings)
            self.network.int_steps = config['integration_steps']
        else:
            from models.TransMorph_bspl import TranMorphBSplineNet
            self.network = TranMorphBSplineNet(settings)
            self.network.transform.svf_steps = config['integration_steps']

    def forward(self, moving, fixed):
        if self.model_name == 'TransMorph':
            return self.network(torch.cat((moving, fixed), dim=1))
        warped, field, displacement = self.network((moving, fixed))
        if self.model_name == 'TransMorph_diff':
            scale = displacement.new_tensor([(n - 1) / 2 for n in moving.shape[2:]]).view(1, 3, 1, 1, 1)
            displacement = displacement * scale
        return warped, displacement


def make_optimizer(model, config):
    return torch.optim.Adam(model.parameters(), lr=config['lr'], amsgrad=True)


def training_loss(model, moving, fixed, config, masks=None):
    shape = config['padded_shape']
    widths = [n - current for n, current in zip(shape, moving.shape[2:])]
    if min(widths) < 0:
        raise ValueError('Input exceeds model grid')
    padding = (0, widths[2], 0, widths[1], 0, widths[0])
    source, target = F.pad(moving, padding), F.pad(fixed, padding)
    d, h, w = config['native_shape']
    if config['model'] == 'TransMorph':
        warped, flow = model(source, target)
    else:
        warped, flow, displacement = model.network((source, target))
    sigma = config['architecture']['image_sigma'] if config['model'] == 'TransMorph_diff' else None
    similarity = similarity_term(warped[..., :d, :h, :w], fixed, config, (masks or {}).get('fixed'), sigma)
    if config['model'] == 'TransMorph_diff':
        regularization = model.network.scale_reg_loss()
        loss = similarity + regularization
    else:
        regularization = losses.Grad3d(penalty='l2')(flow[..., :d, :h, :w], None)
        loss = similarity + config['smooth_weight'] * regularization
    return dict(loss=loss, similarity=similarity, regularization=regularization)
