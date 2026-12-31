import torch
from torch import nn
from torch.nn import functional as F
from similarity_losses import similarity_term

import losses


MODEL_NAMES = ('PVT', 'ViTVNet', 'nnFormer')
DEFAULT_LR = 0.0001


def architecture_settings(model_name):
    if model_name == 'PVT':
        from models.configs_PVT import get_3DPVTNet_config
        settings = get_3DPVTNet_config().to_dict()
        settings.pop('img_size')
        settings.pop('norm_layer')
        settings['norm_layer'] = 'LayerNorm(eps=1e-6)'
    elif model_name == 'ViTVNet':
        from models.configs_ViTVNet import get_3DReg_config
        settings = get_3DReg_config().to_dict()
    elif model_name == 'nnFormer':
        settings = dict(embed_dim=96, depths=[2, 2, 4, 2], heads=[4, 4, 8, 8],
                        decoder_depths=[2, 4, 2], decoder_heads=[8, 8, 4],
                        patch_size=4, window_size=[5, 6, 7], drop_path_rate=0.2)
    else:
        raise ValueError(f'Unknown model: {model_name}')
    import json
    return json.loads(json.dumps(settings))


def model_settings(model_name):
    return dict(architecture=architecture_settings(model_name))


class RegistrationModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        name = config['model']
        shape = tuple(config['padded_shape'])
        if len(shape) != 3 or any(n < 32 or n % 32 for n in shape):
            raise ValueError('Model grid must have three dimensions, each a positive multiple of 32')
        expected = architecture_settings(name)
        if name == 'nnFormer':   # the window follows the grid (padded_shape/32); older checkpoints keep [5, 6, 7]
            expected['window_size'] = config['architecture'].get('window_size', expected['window_size'])
        if config['architecture'] != expected:
            raise ValueError('Checkpoint architecture differs from the supplied model configuration')
        if name == 'PVT':
            from models.PVT import PVTVNetSkip
            from models.configs_PVT import get_3DPVTNet_config
            settings = get_3DPVTNet_config()
            settings.img_size = shape
            self.network = PVTVNetSkip(settings)
        elif name == 'ViTVNet':
            from models.ViTVNet import ViTVNet
            from models.configs_ViTVNet import get_3DReg_config
            self.network = ViTVNet(get_3DReg_config(), img_size=shape)
        else:
            from models.nnFormer.Swin_Unet_l_gelunorm import swintransformer
            self.network = swintransformer(img_size=shape, window_size=list(config['architecture']['window_size']))

    def forward(self, moving, fixed):
        return self.network(torch.cat((moving, fixed), dim=1))


def make_optimizer(model, config):
    return torch.optim.Adam(model.parameters(), lr=config['lr'], amsgrad=True)


def training_loss(model, moving, fixed, config, masks=None):
    shape = config['padded_shape']
    widths = [n - current for n, current in zip(shape, moving.shape[2:])]
    padding = (0, widths[2], 0, widths[1], 0, widths[0])
    warped, flow = model(F.pad(moving, padding), F.pad(fixed, padding))
    d, h, w = config['native_shape']
    warped, flow = warped[..., :d, :h, :w], flow[..., :d, :h, :w]
    similarity = similarity_term(warped, fixed, config, (masks or {}).get('fixed'))
    regularization = losses.Grad3d(penalty='l2')(flow, None)
    loss = similarity + config['smooth_weight'] * regularization
    return dict(loss=loss, similarity=similarity, regularization=regularization)
