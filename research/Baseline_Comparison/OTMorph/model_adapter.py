import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F
from similarity_losses import similarity_term


MODEL_NAMES = ('OTMorph',)
DEFAULT_LR = 0.0002


def model_settings(variant, args):
    # Official scripts/train.sh: registUnet with encoder 16,32,32,32,32 and decoder 32,32,32,8,8,3 (diffeomorphic,
    # 7 squaring steps), transport UNet(1, 1, base_factor=32), critic ResNet_D(128, nc=1), --loss_alpha 10, --OTsteps 100.
    return dict(encoder_channels=[16, 32, 32, 32, 32], decoder_channels=[32, 32, 32, 8, 8, 3],
                transport_base=32, critic_size=128, ot_alpha=args.ot_alpha, ot_steps=args.ot_steps)


class RegistrationModel(nn.Module):
    """Transport network T (moving -> fixed domain), registration network G and transport critic f.

    G receives [T(moving), fixed] and warps the original moving image, as in the official OTMorph model.
    """

    def __init__(self, config):
        super().__init__()
        shape = config['padded_shape']
        if len(shape) != 3 or any(n < 16 or n % 16 for n in shape):
            raise ValueError('OTMorph needs a grid divisible by 16 (four downsampling levels)')
        from network.networks import registUnetBlock, init_weights, weights_init_ResNetD
        from network.network_unet import UNet
        from network.network_resnet import ResNet_D
        # registUnetBlock(input_nc=2, ...) with diffLayer=True, as built by the official define_G
        self.registration = registUnetBlock(2, list(config['encoder_channels']), list(config['decoder_channels']), True)
        self.transport = UNet(1, 1, base_factor=config['transport_base'])
        self.critic = ResNet_D(config['critic_size'], nc=1, spatial_size=tuple(shape))
        # Official initialisation (--init_type normal for G and T; ResNet_D's own kaiming rule for f)
        init_weights(self.registration, init_type='normal')
        init_weights(self.transport, init_type='normal')
        self.critic.apply(weights_init_ResNetD)
        # Iterations since the last critic update; a buffer so it is saved and restored with the checkpoint.
        self.register_buffer('ot_iteration', torch.zeros((), dtype=torch.long))
        self.transported = None

    def forward(self, moving, fixed):
        transported = self.transport(moving)
        self.transported = transported
        warped, flow = self.registration(torch.cat((transported, fixed, moving), dim=1))
        return warped, flow


def make_optimizer(model, config):
    # Official: two Adam optimizers (G+T and f), lr 2e-4, weight decay 1e-10, default betas. One Adam with the same
    # settings is equivalent: Adam's state is per parameter and parameters without a gradient are skipped, and the
    # critic only receives a gradient on its update iterations.
    return torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=1e-10)


def gradient_l2(flow):
    """Official models/loss.gradientLoss('l2')."""
    dD = flow[:, :, 1:, :, :] - flow[:, :, :-1, :, :]
    dH = flow[:, :, :, 1:, :] - flow[:, :, :, :-1, :]
    dW = flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1]
    return ((dD * dD).mean() + (dH * dH).mean() + (dW * dW).mean()) / 3.0


def critic_step(model, source, target):
    """Official backward_f: gradient of f(T(moving)) - f(fixed) for the critic only, T fixed.

    Run before the generator graph is built and back-propagated here, one term at a time (the gradients add up to
    the official loss's), so the critic and generator graphs never coexist in GPU memory. The optimizer step that
    follows updates the critic with these gradients; it receives none from the generator loss.
    """
    with torch.no_grad():
        transported = model.transport(source)
    fake = model.critic(transported).mean()
    fake.backward()
    real = model.critic(target).mean()
    (-real).backward()
    return (fake - real).detach()


def training_loss(model, moving, fixed, config, masks=None):
    from registration_common import pad, crop
    source, target = pad(moving, config['padded_shape']), pad(fixed, config['padded_shape'])
    # Critic update every ot_steps training iterations (official optimize_parameters with OTsteps).
    critic = source.new_zeros(())
    if model.training and torch.is_grad_enabled():
        model.ot_iteration += 1
        if int(model.ot_iteration) >= config['ot_steps']:
            model.ot_iteration.zero_()
            critic = critic_step(model, source, target)
    warped, flow = model(source, target)
    transported = model.transported
    # Generator step (official backward_G): the critic is frozen, so its parameters enter detached.
    frozen = {name: value.detach() for name, value in model.critic.named_parameters()}
    transport_cost = F.mse_loss(transported, source)
    transport = transport_cost - functional_call(model.critic, frozen, (transported,)).mean()
    similarity = similarity_term(crop(warped, config['native_shape']), fixed, config, (masks or {}).get('fixed'))
    regularization = gradient_l2(crop(flow, config['native_shape']))
    loss = transport + config['ot_alpha'] * (similarity + config['smooth_weight'] * regularization)
    return dict(loss=loss, similarity=similarity, regularization=regularization, transport=transport, critic=critic)
