import math

import torch
import torch.nn.functional as F
from torch import nn


def norm3d(name, channels):
    if name == 'instance':
        return nn.InstanceNorm3d(channels)
    return nn.GroupNorm(math.gcd(8, channels), channels)


class ConvBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch, norm='instance'):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1)
        self.n1 = norm3d(norm, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1)
        self.n2 = norm3d(norm, out_ch)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, value):
        return self.act(self.n2(self.conv2(self.act(self.n1(self.conv1(value))))))


class Down3D(nn.Module):
    def __init__(self, channels, norm):
        super().__init__()
        self.down = nn.Conv3d(channels, channels, 3, stride=2, padding=1)
        self.n = norm3d(norm, channels)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, value):
        return self.act(self.n(self.down(value)))


class Up3D(nn.Module):
    def __init__(self, in_ch, out_ch, norm):
        super().__init__()
        self.post = nn.Conv3d(in_ch, out_ch, 1)
        self.norm = norm3d(norm, out_ch)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, value, shape):
        value = self.post(value)
        value = F.interpolate(value, size=shape, mode='trilinear', align_corners=True)
        return self.act(self.norm(value))


class UNet3DFeat(nn.Module):
    def __init__(self, in_ch=1, feat_ch=32, base_ch=24, depth=4,
                 norm='instance', use_fpn=True, feature_mode='dense'):
        super().__init__()
        self.depth = depth
        self.feature_mode = feature_mode
        self.use_fpn = use_fpn
        channels = [base_ch * 2 ** i for i in range(depth)]
        self.enc = nn.ModuleList()
        for channel in channels:
            self.enc.append(ConvBlock3D(in_ch, channel, norm))
            in_ch = channel
        self.downs = nn.ModuleList([Down3D(c, norm) for c in channels[:-1]])
        self.bot = ConvBlock3D(channels[-1], channels[-1], norm)
        if feature_mode == 'pyramid':
            self.pyramid_proj = nn.ModuleList([nn.Conv3d(c, feat_ch, 1) for c in channels])
            return
        self.ups = nn.ModuleList([Up3D(channels[i], channels[i - 1], norm) for i in range(depth - 1, 0, -1)])
        self.dec = nn.ModuleList([ConvBlock3D(2 * channels[i - 1], channels[i - 1], norm)
                                 for i in range(depth - 1, 0, -1)])
        if use_fpn:
            output_ch = max(base_ch, feat_ch)
            self.fpn_proj = nn.Conv3d(sum(channels[:-1]), output_ch, 1)
            self.fpn_out = nn.Sequential(nn.Conv3d(output_ch, output_ch, 3, padding=1),
                                         norm3d(norm, output_ch), nn.LeakyReLU(0.1),
                                         nn.Conv3d(output_ch, feat_ch, 1))
        else:
            self.head = nn.Sequential(nn.Conv3d(base_ch, base_ch, 3, padding=1),
                                      norm3d(norm, base_ch), nn.LeakyReLU(0.1),
                                      nn.Conv3d(base_ch, feat_ch, 1))

    def fuse_pyramid(self, features):
        target = features[0].shape[2:]
        offset = 0
        result = None
        for feature in features:
            count = feature.shape[1]
            weight = self.fpn_proj.weight[:, offset:offset + count]
            projected = F.conv3d(feature, weight, bias=None)
            if projected.shape[2:] != target:
                projected = F.interpolate(projected, size=target, mode='trilinear', align_corners=True)
            result = projected if result is None else result + projected
            offset += count
        return result + self.fpn_proj.bias.reshape(1, -1, 1, 1, 1)

    def forward(self, image, output_levels=None):
        smallest = [math.ceil(n / 2 ** (self.depth - 1)) for n in image.shape[2:]]
        if math.prod(smallest) <= 1:
            raise ValueError('Volume is too small for this U-Net depth; reduce depth or feature_scale')
        skips = []
        value = image
        for index, encoder in enumerate(self.enc):
            value = encoder(value)
            skips.append(value)
            if index < len(self.downs):
                value = self.downs[index](value)
        value = self.bot(value)
        if self.feature_mode == 'pyramid':
            if output_levels is None or any(i < 0 or i >= self.depth for i in output_levels):
                raise ValueError('Pyramid extraction requires valid encoder level indices')
            skips[-1] = value
            maps = {}
            fused = None
            for index in range(self.depth - 1, min(output_levels) - 1, -1):
                projected = self.pyramid_proj[index](skips[index])
                if self.use_fpn and fused is not None:
                    target = projected.shape[2:]
                    axes = [torch.arange(n, device=image.device, dtype=torch.float32) / 2 for n in target]
                    points = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1)
                    scale = points.new_tensor([max(n - 1, 1) for n in fused.shape[2:]])
                    grid = (2 * points / scale - 1).flip(-1)[None].expand(image.shape[0], -1, -1, -1, -1)
                    with torch.autocast(image.device.type, enabled=False):
                        projected = projected + F.grid_sample(fused.float(), grid, padding_mode='border', align_corners=True)
                fused = projected
                if index in output_levels:
                    maps[index] = projected
            return tuple(maps[index] for index in output_levels)
        features = []
        for up, decoder, skip in zip(self.ups, self.dec, reversed(skips[:-1])):
            value = up(value, skip.shape[2:])
            value = decoder(torch.cat((value, skip), dim=1))
            features.append(value)
        if not self.use_fpn:
            return self.head(value)
        return self.fpn_out(self.fuse_pyramid(list(reversed(features))))
