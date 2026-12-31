import torch
from torch import nn


class DisplacementHead(nn.Module):
    """MLP from [fixed feature, attention message, correspondence offsets (, match statistics)] to a node vector.

    offset_channels is 3 for one head-averaged offset, or 4 per attention head (3 offset components and the head's
    confidence) when every head's vote is passed: the MLP then learns which head to trust at each node.
    """

    def __init__(self, d_feat, hidden=64, max_magnitude=0.0, uncertainty=False, offset_channels=3, inputs='all',
                 mode='mlp'):
        super().__init__()
        if inputs not in ('all', 'offsets'):
            raise ValueError(f'Unknown head inputs: {inputs}')
        self.max_magnitude, self.uncertainty = max_magnitude, uncertainty
        # offsets: the two feature inputs are zeroed (the layer sizes stay the same), so the vector depends only on the
        # matched offsets, their confidences and the match statistics.
        self.offsets_only = inputs == 'offsets'
        # direct: the MLP outputs one logit per attention head and the node vector is the softmax-weighted mean of the
        # heads' matched offsets (offset_channels = 4 per head: 3 offset components, then the confidences).
        self.direct_heads = offset_channels // 4 if mode == 'direct' else 0
        if mode == 'direct' and (offset_channels % 4 or not self.direct_heads):
            raise ValueError('The direct head needs per-head offsets')
        self.mlp = nn.Sequential(nn.Linear(2 * d_feat + offset_channels + (3 if uncertainty else 0), hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, self.direct_heads or 3))
        nn.init.normal_(self.mlp[-1].weight, mean=0, std=1e-5)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, fixed_features, moving_features, initial_displacement, uncertainty=None):
        if self.offsets_only:
            fixed_features, moving_features = torch.zeros_like(fixed_features), torch.zeros_like(moving_features)
        inputs = [fixed_features, moving_features, initial_displacement]
        if self.uncertainty:
            if uncertainty is None:
                raise ValueError('The uncertainty-enabled head needs correspondence statistics')
            inputs.append(uncertainty)
        result = self.mlp(torch.cat(inputs, -1))
        if self.direct_heads:
            h = self.direct_heads
            offsets = initial_displacement[..., :3 * h].float().reshape(*initial_displacement.shape[:-1], h, 3)
            result = (torch.softmax(result.float(), -1).unsqueeze(-1) * offsets).sum(-2)
        if self.max_magnitude > 0:
            result = self.max_magnitude * torch.tanh(result / self.max_magnitude)
        return result
