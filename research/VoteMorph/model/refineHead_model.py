import torch
import torch.nn.functional as F
from torch import nn

from .unet_model import ConvBlock3D, Down3D


class RefineHead(nn.Module):
    """Small dense U-Net that corrects the graph field at native resolution.

    Input: fixed image, moving image warped by the current field, and the current field (5 channels).
    Output: a residual field in voxels (a velocity for the SVF models), composed after the last graph stage like
    any other stage. The last layer starts near zero, so training begins from the graph-only registration.
    """

    def __init__(self, channels=16, norm='group'):
        super().__init__()
        widths = [channels, 2 * channels, 4 * channels]
        self.encoders = nn.ModuleList()
        in_channels = 5
        for width in widths:
            self.encoders.append(ConvBlock3D(in_channels, width, norm))
            in_channels = width
        self.downs = nn.ModuleList([Down3D(width, norm) for width in widths[:-1]])
        self.decoders = nn.ModuleList([ConvBlock3D(widths[index] + widths[index - 1], widths[index - 1], norm)
                                       for index in range(len(widths) - 1, 0, -1)])
        self.output = nn.Conv3d(channels, 3, 3, padding=1)
        nn.init.normal_(self.output.weight, mean=0, std=1e-5)
        nn.init.zeros_(self.output.bias)

    def forward(self, fixed, warped, field):
        value = torch.cat((fixed, warped, field), 1)
        skips = []
        for index, encoder in enumerate(self.encoders):
            value = encoder(value)
            if index < len(self.downs):
                skips.append(value)
                value = self.downs[index](value)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            value = F.interpolate(value, size=skip.shape[2:], mode='trilinear', align_corners=True)
            value = decoder(torch.cat((value, skip), 1))
        return self.output(value)
