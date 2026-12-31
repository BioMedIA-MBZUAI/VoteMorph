import argparse
import io

import torch

from model_adapter import MODEL_NAME, DEFAULT_LR, RegistrationModel, add_model_arguments, model_settings, training_loss


def zero_head(model):
    if MODEL_NAME == 'CycleMorph':
        heads = [model.forward_net.model.outconv.upconv, model.backward_net.model.outconv.upconv]
    elif MODEL_NAME == 'MIDIR':
        heads = [model.network.out_layer]
    else:
        heads = [model.network.flow_mean]
    with torch.no_grad():
        for head in heads:
            head.weight.zero_()
            head.bias.zero_()


def main():
    parser = argparse.ArgumentParser(description='Synthetic model, gradient, identity and checkpoint checks')
    parser.add_argument('--device', default='cpu')
    add_model_arguments(parser)
    args = parser.parse_args()
    torch.manual_seed(17)
    shape = (16, 32, 16)
    config = dict(model=MODEL_NAME, native_shape=list(shape), padded_shape=list(shape), lr=DEFAULT_LR, smooth_weight=0.02)
    config.update(model_settings(args))
    model = RegistrationModel(config).to(args.device)
    zero_head(model)
    model.eval()
    source = torch.rand(1, 1, *shape, device=args.device)
    target = torch.rand_like(source)
    with torch.no_grad():
        warped, displacement = model(source, target)
    torch.testing.assert_close(displacement, torch.zeros_like(displacement), atol=1e-5, rtol=0)
    torch.testing.assert_close(warped, source, atol=1e-5, rtol=0)
    if MODEL_NAME == 'VoxelMorph-diff':
        with torch.no_grad():
            model.network.flow_mean.bias[0] = 1.0
            _, displacement = model(source, target)
        expected = (shape[0] - 1) / (shape[0] // 2 - 1)
        torch.testing.assert_close(displacement[0, 0, 8, 16, 8], displacement.new_tensor(expected), atol=0.03, rtol=0)
        zero_head(model)
    if MODEL_NAME == 'MIDIR':
        import transformation
        displacement = torch.zeros(1, 3, *shape, device=args.device)
        displacement[:, 0] = 1
        warped = transformation.warp(source, displacement)
        torch.testing.assert_close(warped[:, :, :-1], source[:, :, 1:], atol=1e-5, rtol=0)
    model.train()
    terms = training_loss(model, source, target, config)
    assert torch.isfinite(terms['loss']), 'Nonfinite loss'
    terms['loss'].backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients), 'Invalid gradients'
    if MODEL_NAME == 'CycleMorph':
        assert any(parameter.grad is not None for parameter in model.backward_net.parameters())
    model.eval()
    with torch.no_grad():
        expected_image, expected_displacement = model(source, target)
    buffer = io.BytesIO()
    torch.save(dict(config=config, state_dict=model.state_dict()), buffer)
    buffer.seek(0)
    payload = torch.load(buffer, weights_only=True, map_location='cpu')
    restored = RegistrationModel(payload['config']).to(args.device)
    restored.load_state_dict(payload['state_dict'], strict=True)
    restored.eval()
    with torch.no_grad():
        actual_image, actual_displacement = restored(source, target)
    torch.testing.assert_close(actual_image, expected_image)
    torch.testing.assert_close(actual_displacement, expected_displacement)
    print(f'{MODEL_NAME}: identity, deformation units, finite backward pass and checkpoint checks passed on {args.device}')


if __name__ == '__main__':
    main()
