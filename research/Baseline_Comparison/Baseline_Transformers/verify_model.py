import argparse
import gc
import io

import torch

from model_adapter import MODEL_NAMES, DEFAULT_LR, RegistrationModel, model_settings, make_optimizer, training_loss


def registration_head(model, name):
    if name == 'ViTVNet':
        return model.network.reg_head[0]
    if name == 'PVT':
        return model.network.reg_head[0]
    return model.network.reg_head[0]


def verify_geometry(device):
    from models.nnFormer.Swin_Unet_l_gelunorm import window_partition, window_reverse, WindowAttention
    x = torch.arange(2 * 10 * 12 * 14 * 3, device=device).reshape(2, 10, 12, 14, 3)
    torch.testing.assert_close(window_reverse(window_partition(x, (5, 6, 7)), (5, 6, 7), 10, 12, 14), x)
    attention = WindowAttention(12, (5, 6, 7), 4).to(device)
    assert attention.relative_position_index.unique().numel() == 9 * 11 * 13


def verify_one(name, device):
    torch.manual_seed(17)
    shape = (32, 64, 32)
    config = dict(model=name, model_revision=1, native_shape=list(shape), padded_shape=list(shape),
                  lr=DEFAULT_LR, smooth_weight=0.02, **model_settings(name))
    model = RegistrationModel(config).to(device)
    head = registration_head(model, name)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    model.eval()
    source = torch.rand(1, 1, *shape, device=device)
    target = torch.rand_like(source)
    with torch.no_grad():
        warped, displacement = model(source, target)
    assert warped.shape == source.shape and displacement.shape == (1, 3, *shape)
    torch.testing.assert_close(displacement, torch.zeros_like(displacement), atol=1e-5, rtol=0)
    torch.testing.assert_close(warped, source, atol=1e-5, rtol=0)
    with torch.no_grad():
        head.bias[0] = 1
        shifted, _ = model(source, target)
    torch.testing.assert_close(shifted[:, :, :-1], source[:, :, 1:], atol=1e-5, rtol=0)
    with torch.no_grad():
        torch.nn.init.normal_(head.weight, std=1e-5)
        head.bias.zero_()
    optimizer = make_optimizer(model, config)
    model.train()
    terms = training_loss(model, source, target, config)
    assert torch.isfinite(terms['loss']), 'Nonfinite loss'
    terms['loss'].backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients), 'Invalid gradients'
    assert head.weight.grad.abs().sum() > 0, 'Registration head received no gradient'
    optimizer.step()
    model.eval()
    with torch.no_grad():
        expected_image, expected_displacement = model(source, target)
    buffer = io.BytesIO()
    torch.save(dict(config=config, state_dict=model.state_dict()), buffer)
    buffer.seek(0)
    payload = torch.load(buffer, weights_only=True, map_location='cpu')
    restored = RegistrationModel(payload['config']).to(device)
    restored.load_state_dict(payload['state_dict'], strict=True)
    restored.eval()
    with torch.no_grad():
        actual_image, actual_displacement = restored(source, target)
    torch.testing.assert_close(actual_image, expected_image)
    torch.testing.assert_close(actual_displacement, expected_displacement)
    print(f'{name}: output shapes, identity, displacement axis, backward/optimizer and checkpoint reload passed on {device}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Synthetic numerical checks using the full supplied architectures')
    parser.add_argument('--model', choices=(*MODEL_NAMES, 'all'), default='all')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    verify_geometry(args.device)
    for name in MODEL_NAMES if args.model == 'all' else (args.model,):
        verify_one(name, args.device)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
