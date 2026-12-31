from collections.abc import Iterable

import torch
from torch import nn
from torch.nn.init import trunc_normal_


def to_3tuple(value):
    values = tuple(value) if isinstance(value, Iterable) else (value,) * 3
    if len(values) != 3:
        raise ValueError('Expected three spatial dimensions')
    return values


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)
        if not 0 <= self.drop_prob < 1:
            raise ValueError('Drop probability must be in [0, 1)')

    def forward(self, x):
        if not self.training or self.drop_prob == 0:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = (keep + torch.rand(shape, dtype=x.dtype, device=x.device)).floor()
        return x.div(keep) * mask
