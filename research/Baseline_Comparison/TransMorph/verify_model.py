import argparse
import gc
import io

import torch

from model_adapter import MODEL_NAMES, DEFAULT_LR, RegistrationModel, model_settings, make_optimizer, training_loss


def verify_geometry(device):
    from models.TransMorph import window_partition, window_reverse, WindowAttention, SpatialTransformer
    from models.TransMorph_diff import gen_identity_map, Bilinear
    from models.transformation import warp, svf_exp, CubicBSplineFFDTransform
    shape = (32, 64, 32)
    source = torch.rand(1, 1, *shape, device=device)
    zero = torch.zeros(1, 3, *shape, device=device)
    torch.testing.assert_close(warp(source, zero), source, atol=1e-5, rtol=0)
    torch.testing.assert_close(SpatialTransformer(shape).to(device)(source, zero), source, atol=1e-5, rtol=0)
    torch.testing.assert_close(Bilinear()(source, gen_identity_map(shape)[None].to(device)), source, atol=1e-5, rtol=0)
    for axis in range(3):
        displacement = zero.clone()
        displacement[:, axis] = 1
        warped = warp(source, displacement)
        selected = [slice(None)] * 5
        shifted = [slice(None)] * 5
        selected[axis + 2] = slice(None, -1)
        shifted[axis + 2] = slice(1, None)
        torch.testing.assert_close(warped[tuple(selected)], source[tuple(shifted)], atol=1e-5, rtol=0)
        integrated = svf_exp(displacement, steps=7)
        torch.testing.assert_close(integrated[:, :, 8:-8, 8:-8, 8:-8], displacement[:, :, 8:-8, 8:-8, 8:-8], atol=1e-5, rtol=0)
    coefficients = torch.ones(1, 3, 14, 24, 14, device=device)
    transform = CubicBSplineFFDTransform(3, img_size=shape, cps=(3, 3, 3), svf=True)
    velocity, displacement = transform(coefficients)
    assert tuple(velocity.shape) == (1, 3, *shape) and displacement.shape == velocity.shape
    torch.testing.assert_close(velocity, torch.ones_like(velocity), atol=1e-5, rtol=0)
    x = torch.arange(2 * 10 * 12 * 14 * 3, device=device).reshape(2, 10, 12, 14, 3)
    torch.testing.assert_close(window_reverse(window_partition(x, (5, 6, 7)), (5, 6, 7), 10, 12, 14), x)
    attention = WindowAttention(12, (5, 6, 7), 4).to(device)
    assert attention.relative_position_index.unique().numel() == 9 * 11 * 13
    print('Shared geometry: identity, displacement axes, integration, B-spline grid and Swin windows passed', flush=True)


def head_for(model):
    if model.model_name == 'TransMorph':
        return model.network.reg_head[0]
    if model.model_name == 'TransMorph_diff':
        return model.network.flow_mean
    return model.network.out_layer


def verify_one(name, device):
    torch.manual_seed(17)
    shape = (32, 64, 32)
    config = dict(model=name, model_revision=1, native_shape=list(shape), padded_shape=list(shape),
                  lr=DEFAULT_LR, smooth_weight=None if name == 'TransMorph_diff' else 0.02,
                  **model_settings(name))
    model = RegistrationModel(config).to(device)
    head = head_for(model)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    source = torch.rand(1, 1, *shape, device=device)
    target = torch.rand_like(source)
    model.eval()
    with torch.no_grad():
        warped, displacement = model(source, target)
    assert warped.shape == source.shape and displacement.shape == (1, 3, *shape)
    torch.testing.assert_close(displacement, torch.zeros_like(displacement), atol=1e-5, rtol=0)
    torch.testing.assert_close(warped, source, atol=1e-5, rtol=0)
    with torch.no_grad():
        head.bias[0] = 1
        shifted, displacement = model(source, target)
    if name == 'TransMorph':
        torch.testing.assert_close(shifted[:, :, :-1], source[:, :, 1:], atol=1e-5, rtol=0)
    else:
        expected = (shape[0] - 1) / (shape[0] // 2 - 1) if name == 'TransMorph_diff' else 1.0
        torch.testing.assert_close(displacement[0, 0, 16, 32, 16], displacement.new_tensor(expected), atol=0.02, rtol=0)
    with torch.no_grad():
        torch.nn.init.normal_(head.weight, std=1e-5)
        head.bias.zero_()
    optimizer = make_optimizer(model, config)
    model.train()
    terms = training_loss(model, source, target, config)
    assert torch.isfinite(terms['loss']), 'Nonfinite loss'
    terms['loss'].backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients), 'Invalid gradients'
    assert head.weight.grad.abs().sum() > 0, 'No gradient reached the output head'
    if name == 'TransMorph_diff':
        assert model.network.flow_sigma.weight.grad is not None
        assert model.network.flow_sigma.bias.grad.abs().sum() > 0
    optimizer.step()
    model.eval()
    with torch.no_grad():
        expected_image, expected_displacement = model(source, target)
        repeat_image, repeat_displacement = model(source, target)
    torch.testing.assert_close(repeat_image, expected_image)
    torch.testing.assert_close(repeat_displacement, expected_displacement)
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
    print(f'{name}: shapes, identity, displacement units, backward/optimizer, deterministic evaluation and checkpoint reload passed on {device}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Synthetic checks with the full supplied TransMorph architectures')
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
