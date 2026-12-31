"""GMF: global-aware multi-scale fusion network (Zhang, Luan, Duan, Zhou, Optics & Laser Technology 194:114437, 2026).

No official code is released (the paper's data statement: "available on request"), so this module is written from
the paper. Equation and figure numbers refer to the paper; every choice the paper leaves open is marked INTERPRETATION
and listed in README_GMF.md.

Structure (Sec. 3.1, Figs. 1-3):
  - a weight-shared five-level encoder (Fig. 2a: Conv / AvgPool + 2 x Conv, each level followed by TMAF, instance
    norm and LeakyReLU) applied to the moving and the fixed image;
  - a coarse-to-fine decoder that predicts a residual field at every level with the coarse-to-fine decoder block
    (CFD, Fig. 3: Conv, IN-LReLU, Conv, GDLAM, IN-LReLU, field head) on the fixed features and the moving features
    warped by the current field, fuses it with the deformation field fusion of Eq. (10),
    phi_s = phi_{s-1} o varphi_s + varphi_s, and upsamples with Up(2 phi) (Eq. 10).
The encoder layout, the five levels and the fusion of Eq. (10) are those of ModeTv2 (Wang et al., MedIA 2025), whose
released decoder computes exactly flow = up(2 (warp(flow, w) + w)); its widths (2c ... 32c with c = 4) are used
because the paper does not give GMF's (INTERPRETATION).
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


def warp(image, flow):
    """Backward warp with a voxel displacement (same convention as baseline_runtime.warp_tensor)."""
    axes = [torch.arange(n, device=flow.device, dtype=flow.dtype) for n in flow.shape[2:]]
    locations = torch.stack(torch.meshgrid(*axes, indexing='ij'), 0)[None] + flow
    grid = torch.stack([2 * locations[:, i] / (flow.shape[i + 2] - 1) - 1 for i in (2, 1, 0)], -1)
    return F.grid_sample(image.float(), grid.float(), mode='bilinear', padding_mode='zeros', align_corners=True)


class MultiScale(nn.Module):
    """Eq. (1): ReLU(W3 * x) + ReLU(W5 * x) + ReLU(W7 * x), channel count kept."""

    def __init__(self, channels, kernels=(3, 5, 7)):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv3d(channels, channels, k, padding=k // 2) for k in kernels)

    def forward(self, x):
        return sum(F.relu(conv(x)) for conv in self.convs)


def eca_kernel(channels, gamma=2, b=1):
    """'k is the dynamic size of the convolution kernel' (Eq. 2): the ECA-Net rule, rounded to an odd size
    (INTERPRETATION)."""
    k = int(abs((math.log2(channels) + b) / gamma))
    return k if k % 2 else k + 1


class TMAF(nn.Module):
    """Temporal multi-scale attention fusion (Sec. 3.2, Fig. 2b) of two feature maps T1, T2 of one level.

    Both pass through their own multi-scale convolutions (Eq. 1). Channel weights: global average and max pooling of
    each, a 1-D convolution over the four pooled vectors and a softmax across T1/T2 (Eq. 2). Spatial weights: channel
    average and max of each, a 3-D convolution and a softmax across T1/T2 (Eq. 3). Fusion (Eq. 4):
    W^(n) = Wc^(n) + Ws^(n) + 1 and F = W^(1) T1 + W^(2) T2, applied to T1 and T2 themselves (Fig. 2b).
    """

    def __init__(self, channels, spatial_kernel=7):
        super().__init__()
        self.scale1, self.scale2 = MultiScale(channels), MultiScale(channels)
        k = eca_kernel(channels)
        self.channel = nn.Conv1d(4, 2, k, padding=k // 2)
        self.spatial = nn.Conv3d(4, 2, spatial_kernel, padding=spatial_kernel // 2)

    def forward(self, t1, t2):
        m1, m2 = self.scale1(t1), self.scale2(t2)
        dims = (2, 3, 4)
        pooled = torch.stack((m1.mean(dims), m1.amax(dims), m2.mean(dims), m2.amax(dims)), 1)       # [B, 4, C]
        wc = torch.softmax(self.channel(pooled), 1)[..., None, None, None]                         # [B, 2, C, 1, 1, 1]
        maps = torch.cat((m1.mean(1, keepdim=True), m1.amax(1, keepdim=True),
                          m2.mean(1, keepdim=True), m2.amax(1, keepdim=True)), 1)                    # [B, 4, D, H, W]
        ws = torch.softmax(self.spatial(maps), 1)                                                   # [B, 2, D, H, W]
        w1 = wc[:, 0] + ws[:, 0:1] + 1
        w2 = wc[:, 1] + ws[:, 1:2] + 1
        return w1 * t1 + w2 * t2


class EncoderLevel(nn.Module):
    """Fig. 2a: [AvgPool] -> Conv (T1) -> Conv (T2) -> TMAF(T1, T2) -> InstanceNorm -> LeakyReLU.

    T1 and T2 are 'the same features [after] different convolutional processes' at two moments of the level
    (Sec. 3.2, Eq. 5). The first level draws one convolution in Fig. 2a; it gets the same two convolutions as the
    others, as in ModeTv2's first level (INTERPRETATION).
    """

    def __init__(self, in_channels, out_channels, pool, spatial_kernel=7):
        super().__init__()
        self.pool = nn.AvgPool3d(2) if pool else nn.Identity()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, 1, 1)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, 1, 1)
        self.fusion = TMAF(out_channels, spatial_kernel)
        self.norm = nn.InstanceNorm3d(out_channels)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x):
        t1 = self.conv1(self.pool(x))
        t2 = self.conv2(t1)
        return self.act(self.norm(self.fusion(t1, t2)))


def channel_shuffle(x, groups):
    b, c = x.shape[:2]
    return x.reshape(b, groups, c // groups, *x.shape[2:]).transpose(1, 2).reshape(x.shape)


class GDLAM(nn.Module):
    """Global dependency learning attention mechanism (Sec. 3.3, Fig. 3).

    Channel attention: an MLP over the channels of every voxel (permute C x D x H x W to D x H x W x C, C -> C/4 ->
    C with ReLU), sigmoid, times the input (Eq. 6). Channel shuffle in four groups (Eq. 7). Spatial attention:
    7^3 conv to C/4, BatchNorm, ReLU, 7^3 conv to C, BatchNorm, sigmoid, times the shuffled map (Eq. 8; layer order
    of the text).
    """

    def __init__(self, channels, rate=4, groups=4, kernel=7):
        super().__init__()
        hidden = max(channels // rate, 1)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, channels))
        self.groups = groups if channels % groups == 0 else 1
        self.spatial = nn.Sequential(nn.Conv3d(channels, hidden, kernel, padding=kernel // 2), nn.BatchNorm3d(hidden),
                                     nn.ReLU(inplace=True), nn.Conv3d(hidden, channels, kernel, padding=kernel // 2),
                                     nn.BatchNorm3d(channels))

    def forward(self, x):
        attention = self.mlp(x.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
        x = channel_shuffle(torch.sigmoid(attention) * x, self.groups)
        return torch.sigmoid(self.spatial(x)) * x


class CoarseToFineDecoder(nn.Module):
    """CFD block (Fig. 3): Conv(cat(M o phi, F)) -> IN-LReLU -> Conv -> GDLAM -> IN-LReLU -> field head.

    The field head ('Diff' in Fig. 3) is a 3^3 convolution to three channels with near-zero initial weights, as
    ModeTv2's RegHead output layer (INTERPRETATION: the figure does not detail it).
    """

    def __init__(self, channels, gdlam_rate=4, shuffle_groups=4, gdlam_kernel=7):
        super().__init__()
        self.conv1 = nn.Conv3d(2 * channels, channels, 3, 1, 1)
        self.norm1 = nn.InstanceNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, 1, 1)
        self.attention = GDLAM(channels, gdlam_rate, shuffle_groups, gdlam_kernel)
        self.norm2 = nn.InstanceNorm3d(channels)
        self.act = nn.LeakyReLU(0.1)
        self.head = nn.Conv3d(channels, 3, 3, 1, 1)
        nn.init.normal_(self.head.weight, 0, 1e-5)
        nn.init.zeros_(self.head.bias)

    def forward(self, fixed, moving):
        x = self.act(self.norm1(self.conv1(torch.cat((moving, fixed), 1))))
        x = self.act(self.norm2(self.attention(self.conv2(x))))
        return self.head(x)


class GMF(nn.Module):
    def __init__(self, in_channels=1, channels=4, levels=5, spatial_kernel=7, gdlam_rate=4, shuffle_groups=4,
                 gdlam_kernel=7):
        super().__init__()
        widths = [2 ** (i + 1) * channels for i in range(levels)]            # 2c, 4c, 8c, 16c, 32c
        self.encoder = nn.ModuleList(EncoderLevel(in_channels if i == 0 else widths[i - 1], w, i > 0, spatial_kernel)
                                     for i, w in enumerate(widths))
        self.decoder = nn.ModuleList(CoarseToFineDecoder(w, gdlam_rate, shuffle_groups, gdlam_kernel) for w in widths)
        self.upsample = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

    def encode(self, x):
        features = []
        for level in self.encoder:
            x = level(x)
            features.append(x)
        return features

    def forward(self, moving, fixed):
        moving_features, fixed_features = self.encode(moving), self.encode(fixed)
        flow = None
        for level in reversed(range(len(self.encoder))):
            m = moving_features[level] if flow is None else warp(moving_features[level], flow)
            residual = self.decoder[level](fixed_features[level], m)                        # varphi_s
            flow = residual if flow is None else warp(flow, residual) + residual            # Eq. (10), DFF
            if level:
                flow = self.upsample(2 * flow)                                              # Eq. (10), Up(2 phi)
        return warp(moving, flow), flow
