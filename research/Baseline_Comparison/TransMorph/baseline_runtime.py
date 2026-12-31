import json
from pathlib import Path

import torch
import torch.nn.functional as F


def pad(image, shape):
    widths = [size - current for size, current in zip(shape, image.shape[2:])]
    if min(widths) < 0:
        raise ValueError('Input exceeds the checkpoint grid')
    return F.pad(image, (0, widths[2], 0, widths[1], 0, widths[0]))


def crop(image, shape):
    return image[..., :shape[0], :shape[1], :shape[2]]


def model_settings(model_name, args):
    from baseline_variants import selection, TM_CONFIGS
    model_name, variant, _ = selection(model_name, getattr(args, 'variant', None))
    if model_name == 'VoxelMorph':
        return {'variant': variant}
    if model_name == 'TransMorph':
        from models import configs_TransMorph
        architecture = getattr(configs_TransMorph, TM_CONFIGS[variant])().to_dict()
        architecture.pop('img_size')
        return dict(variant=variant, architecture=json.loads(json.dumps(architecture)))
    if model_name == 'TransMorph_Bayes':
        from models.configs_TransMorph_Bayes import get_3DTransMorphBayes_config
        settings = get_3DTransMorphBayes_config().to_dict()
        settings.pop('img_size')
        return dict(architecture=json.loads(json.dumps(settings)), mc_samples=args.mc_samples)
    from model_adapter import model_settings as settings
    if model_name in ('TransMorph', 'TransMorph_diff', 'TransMorph_bspl'):
        return settings(model_name, args)
    if model_name in ('PVT', 'ViTVNet', 'nnFormer'):
        return settings(model_name)
    if model_name in ('UTSRMorph', 'OTMorph', 'GroupMorph', 'ModeTv2', 'TransMatch', 'GMF'):
        return settings(variant, args)
    return settings(args)


def make_model(config, device):
    if config['model'] in ('VoxelMorph', 'VxmDense_2'):
        import models
        from baseline_variants import VXM_VARIANTS
        variant = config.get('variant', 'VxmDense_2')
        if variant not in VXM_VARIANTS:
            raise ValueError(f'Unknown VoxelMorph variant: {variant}')
        model = getattr(models, variant)(tuple(config['padded_shape']))
    elif config['model'] == 'TransMorph':
        from models import configs_TransMorph
        from models.TransMorph import TransMorph
        from baseline_variants import TM_CONFIGS
        settings = getattr(configs_TransMorph, TM_CONFIGS[config.get('variant', 'TransMorph')])()
        if set(config['architecture']) != set(settings.keys()) - {'img_size'}:
            raise ValueError('Checkpoint architecture fields do not match the selected TransMorph variant')
        for key, value in config['architecture'].items():
            settings[key] = tuple(value) if isinstance(settings[key], tuple) else value
        settings.img_size = tuple(config['padded_shape'])
        class DenseRegistration(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.network = TransMorph(settings)
            def forward(self, moving, fixed):
                return self.network(torch.cat((moving, fixed), dim=1))
        model = DenseRegistration()
    elif config['model'] == 'TransMorph_Bayes':
        from models.TransMorph_Bayes import TransMorphBayes
        from models.configs_TransMorph_Bayes import get_3DTransMorphBayes_config
        settings = get_3DTransMorphBayes_config()
        for key, value in config['architecture'].items():
            settings[key] = tuple(value) if isinstance(settings[key], tuple) else value
        settings.img_size = tuple(config['padded_shape'])
        model = TransMorphBayes(settings)
    else:
        from model_adapter import RegistrationModel
        model = RegistrationModel(config)
    return model.to(device)


def load_model_state(model, state):
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys or any(not key.endswith('.grid') for key in result.missing_keys):
        raise ValueError(f'Checkpoint architecture mismatch: {result}')


def make_optimizer(model, config):
    if config['model'] in ('VoxelMorph', 'TransMorph_Bayes'):
        return torch.optim.Adam(model.parameters(), lr=config['lr'], amsgrad=True)
    from model_adapter import make_optimizer as make
    return make(model, config)


def predict(model, moving, fixed, config):
    source, target = pad(moving, config['padded_shape']), pad(fixed, config['padded_shape'])
    if config['model'] in ('VoxelMorph', 'TransMorph_Bayes'):
        samples = config.get('mc_samples', 1) if config['model'] == 'TransMorph_Bayes' and not model.training else 1
        total = None
        for _ in range(samples):
            warped, field = model(torch.cat((source, target), dim=1))
            total = field if total is None else total + field
        field = total / samples
        warped, field = crop(warped, config['native_shape']), crop(field, config['native_shape'])
        if samples > 1:
            warped = warp_tensor(moving, field)
        return warped, field
    warped, field = model(source, target)
    return crop(warped, config['native_shape']), crop(field, config['native_shape'])


def normalized_grid(flow):
    axes = [torch.arange(n, device=flow.device, dtype=flow.dtype) for n in flow.shape[2:]]
    locations = torch.stack(torch.meshgrid(*axes, indexing='ij'), 0)[None] + flow
    components = [2 * locations[:, i] / (flow.shape[i + 2] - 1) - 1 for i in (2, 1, 0)]
    return torch.stack(components, -1)


def warp_tensor(image, flow):
    return F.grid_sample(image.float(), normalized_grid(flow.float()), mode='bilinear', padding_mode='zeros', align_corners=True)


def soft_dice_loss(flow, moving_labels, fixed_labels, classes, chunk_size):
    from torch.utils.checkpoint import checkpoint
    grid = normalized_grid(flow.float())
    total, count = flow.new_zeros(()), 0
    for start in range(1, classes, chunk_size):
        indices = torch.arange(start, min(start + chunk_size, classes), device=flow.device).view(1, -1, 1, 1, 1)
        def score(g, moving, fixed, ids):
            source = (moving == ids).float()
            target = (fixed == ids).float()
            active = (source.sum((2,3,4)) + target.sum((2,3,4))) > 0
            warped = F.grid_sample(source, g, mode='bilinear', padding_mode='zeros', align_corners=True)
            intersection = (warped * target).sum((2,3,4))
            denominator = warped.sum((2,3,4)) + target.sum((2,3,4))
            values = (2 * intersection + 1e-6) / (denominator + 1e-6)
            return (1 - values[active]).sum(), active.sum()
        numerator, present = checkpoint(score, grid, moving_labels, fixed_labels, indices, use_reentrant=False)
        total = total + numerator
        count += int(present.item())
    if count == 0:
        raise ValueError('Dice supervision requires foreground labels')
    return total / count


def sample_masks(sample, device):
    return {role: sample[role + '_mask'].to(device) for role in ('fixed', 'moving') if role + '_mask' in sample}


def training_terms(model, moving, fixed, sample, config):
    from similarity_losses import similarity_term
    name = config['model']
    masks = sample_masks(sample, moving.device)
    if name in ('VoxelMorph', 'TransMorph_Bayes'):
        from losses import Grad3d
        warped, flow = predict(model, moving, fixed, config)
        similarity = similarity_term(warped, fixed, config, masks.get('fixed'))
        regularization = Grad3d(penalty='l2')(flow, None)
        terms = dict(loss=similarity + config['smooth_weight'] * regularization,
                     similarity=similarity, regularization=regularization)
    else:
        from model_adapter import training_loss
        captured = []
        if name == 'CycleMorph':
            module = model.forward_net
        elif name in ('MIDIR', 'VoxelMorph-diff', 'TransMorph_diff', 'TransMorph_bspl'):
            module = model.network
        else:
            module = model
        def capture(module, inputs, output):
            if not captured:
                captured.append(output[-1])
        handle = module.register_forward_hook(capture)
        try:
            terms = training_loss(model, moving, fixed, config, masks=masks)
        finally:
            handle.remove()
        flow = captured[0]
        if name in ('VoxelMorph-diff', 'TransMorph_diff'):
            flow = flow * flow.new_tensor([(n-1)/2 for n in config['padded_shape']]).view(1,3,1,1,1)
        flow = crop(flow, config['native_shape'])
    dice = terms['loss'].new_zeros(())
    if config['dice_weight']:
        dice = soft_dice_loss(flow, sample['moving_labels'].to(moving.device), sample['fixed_labels'].to(moving.device),
                              len(config['label_ids']), config['dice_chunk_size'])
    return {**terms, 'dice_loss': dice, 'loss': terms['loss'] + config['dice_weight'] * dice}


def read_checkpoint(path):
    try:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    except Exception as error:
        raise RuntimeError(f'Cannot read checkpoint {path}; no automatic fallback is attempted') from error
    if checkpoint.get('format_version') not in (1, 2, 3) or 'config' not in checkpoint:
        raise ValueError('Use a metadata-bearing checkpoint from this project; legacy raw state dictionaries are unsupported')
    return checkpoint
