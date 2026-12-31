import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .utils_edges import gather_nodes, masked_softmax


class BipartiteAttentionQKV(nn.Module):
    def __init__(self, d_feat, n_heads=4, position_bias='linear', position_hidden=16,
                 normalize_position=False, match_uncertainty=False, dropout=0.0, head_offsets='mean',
                 cosine_scores=False):
        super().__init__()
        if d_feat % n_heads:
            raise ValueError('Feature channels must be divisible by attention heads')
        self.h, self.dk = n_heads, d_feat // n_heads
        self.scale = 1 / math.sqrt(self.dk)
        self.position_kind = position_bias
        self.normalize_position = normalize_position
        self.match_uncertainty = match_uncertainty
        self.per_head = head_offsets == 'per_head'
        self.Wq = nn.Linear(d_feat, d_feat, bias=False)
        self.Wk = nn.Linear(d_feat, d_feat, bias=False)
        self.Wv = nn.Linear(d_feat, d_feat, bias=False)
        self.Wo = nn.Linear(d_feat, d_feat, bias=False)
        if position_bias == 'linear':
            self.rel_bias = nn.Linear(3, n_heads)
        elif position_bias == 'mlp':
            self.rel_bias = nn.Sequential(nn.Linear(4, position_hidden), nn.SiLU(), nn.Linear(position_hidden, n_heads))
        else:
            self.rel_bias = None
        self.drop = nn.Dropout(dropout)
        # Cosine scoring (used where the caller asks for it): one learned inverse temperature per head, starting at 10.
        self.logit_scale = nn.Parameter(torch.full((n_heads,), math.log(10.0))) if cosine_scores else None

    @property
    def offset_channels(self):
        """Size of the correspondence input of the displacement head: per head 3 offset components and 1 confidence."""
        return 4 * self.h if self.per_head else 3

    def _split(self, value):
        return value.reshape(*value.shape[:2], self.h, self.dk)

    def _weights(self, queries, keys, fixed_points, moving_points, indices, valid, spatial_scale=1.0, score_scale=None):
        neighbours = gather_nodes(keys, indices)
        moving_neighbours = gather_nodes(moving_points, indices)
        with torch.autocast(queries.device.type, enabled=False):
            scores = (queries.float().unsqueeze(2) * neighbours.float()).sum(-1) * (self.scale if score_scale is None else score_scale)
            if self.rel_bias is not None:
                relative = moving_neighbours.float() - fixed_points.float().unsqueeze(2)
                if self.normalize_position:
                    relative = relative / spatial_scale
                if self.position_kind == 'mlp':
                    relative = torch.cat((relative, relative.square().sum(-1, keepdim=True).sqrt()), -1)
                scores = scores + self.rel_bias(relative)
            weights = masked_softmax(scores, valid.unsqueeze(-1), dim=2)
        return weights, moving_neighbours

    def _chunks(self, block, fixed_features, arguments, query_chunk, use_checkpoint):
        """Run block over the fixed nodes in chunks of query_chunk; arguments are (tensor, sliced per chunk?) pairs."""
        recompute = use_checkpoint and self.training and torch.is_grad_enabled()
        for start in range(0, fixed_features.shape[1], query_chunk):
            stop = min(start + query_chunk, fixed_features.shape[1])
            part = tuple(value[:, start:stop] if sliced else value for value, sliced in arguments)
            yield checkpoint(block, *part, use_reentrant=False) if recompute else block(*part)

    def messages(self, fixed_features, moving_features, fixed_points, moving_points, indices, valid,
                 query_chunk=32768, use_checkpoint=True, spatial_scale=1.0, moving_support=None):
        """Attention message of every fixed node (no displacement head): the first round of two-round matching."""
        queries = self._split(self.Wq(fixed_features))
        keys = self._split(self.Wk(moving_features))
        values = self._split(self.Wv(moving_features))

        def block(q, k, v, pf, pm, idx, mask):
            if moving_support is not None:
                mask = mask & gather_nodes(moving_support.unsqueeze(-1), idx)[..., 0]
            weights, _ = self._weights(q, k, pf, pm, idx, mask, spatial_scale)
            with torch.autocast(q.device.type, enabled=False):
                message = (self.drop(weights).unsqueeze(-1) * gather_nodes(v, idx).float()).sum(2)
            return self.Wo(message.reshape(q.shape[0], q.shape[1], -1))

        arguments = ((queries, True), (keys, False), (values, False), (fixed_points, True), (moving_points, False),
                     (indices, True), (valid, True))
        return torch.cat(list(self._chunks(block, fixed_features, arguments, query_chunk, use_checkpoint)), 1)

    def forward(self, fixed_features, moving_features, fixed_points, moving_points, indices, valid,
                head, query_chunk=32768, use_checkpoint=True, compute_capacity=True,
                spatial_scale=1.0, fixed_support=None, moving_support=None, cosine=False, weight_dropout=0.0):
        score_scale = None
        if cosine:
            # Parameter-free similarity: cosine of the raw features per head; only the temperature is learned.
            if self.logit_scale is None:
                raise ValueError('cosine scoring needs the module built with cosine_scores=True')
            queries = F.normalize(self._split(fixed_features).float(), dim=-1)
            keys = F.normalize(self._split(moving_features).float(), dim=-1)
            score_scale = self.logit_scale.clamp(max=math.log(100.0)).exp()
        else:
            queries = self._split(self.Wq(fixed_features))
            keys = self._split(self.Wk(moving_features))
        values = self._split(self.Wv(moving_features))
        outputs = []
        mass = fixed_features.new_zeros((fixed_features.shape[0], moving_features.shape[1]), dtype=torch.float32)

        def block(q, k, v, hf, pf, pm, idx, mask, support):
            if moving_support is not None:
                mask = mask & gather_nodes(moving_support.unsqueeze(-1), idx)[..., 0]
            weights, neighbours = self._weights(q, k, pf, pm, idx, mask, spatial_scale, score_scale)
            if weight_dropout and self.training:
                weights = F.dropout(weights, weight_dropout)
            with torch.autocast(q.device.type, enabled=False):
                message = (self.drop(weights).unsqueeze(-1) * gather_nodes(v, idx).float()).sum(2)
                mean_weights = weights.mean(-1)
                matched = mask.any(-1, keepdim=True)
                if self.per_head:
                    # One soft correspondence per head: its expected offset and its peak weight (the confidence).
                    # The head-averaged offset of the 'mean' mode is the mean of these votes.
                    expected_heads = torch.einsum('bnkh,bnkc->bnhc', weights, neighbours.float())
                    offsets = torch.where(matched.unsqueeze(-1), expected_heads - pf.float().unsqueeze(2), torch.zeros_like(expected_heads))
                    if self.normalize_position:
                        offsets = offsets / spatial_scale
                    delta = torch.cat((offsets.flatten(2), weights.amax(2)), -1)
                    expected = None
                else:
                    expected = (mean_weights.unsqueeze(-1) * neighbours.float()).sum(2)
                    expected = torch.where(matched, expected, pf.float())
                    delta = expected - pf.float()
                    if self.normalize_position:
                        delta = delta / spatial_scale
                uncertainty = None
                if self.match_uncertainty:
                    if expected is None:
                        expected = torch.where(matched, (mean_weights.unsqueeze(-1) * neighbours.float()).sum(2), pf.float())
                    count = mask.sum(-1).float()
                    entropy = -(mean_weights * mean_weights.clamp_min(1e-12).log()).sum(-1)
                    entropy = entropy / count.clamp_min(2).log()
                    variance = (mean_weights * (neighbours.float() - expected.unsqueeze(2)).square().sum(-1)).sum(-1)
                    fraction = count / mask.shape[-1]
                    uncertainty = torch.stack((entropy, variance / (spatial_scale ** 2), fraction), -1)
            message = self.Wo(message.reshape(hf.shape[0], hf.shape[1], -1))
            vectors = head(hf, message, delta, uncertainty)
            mass_weights = mean_weights * support.unsqueeze(-1) if compute_capacity else mean_weights.new_empty(0)
            contribution = (mean_weights.new_zeros((hf.shape[0], moving_features.shape[1])).scatter_add(1, idx.long().flatten(1), mass_weights.flatten(1))
                            if compute_capacity else mean_weights.new_empty(0))
            return vectors, contribution

        support = (torch.ones(fixed_features.shape[:2], device=fixed_features.device)
                   if fixed_support is None else fixed_support.float())
        arguments = ((queries, True), (keys, False), (values, False), (fixed_features, True), (fixed_points, True),
                     (moving_points, False), (indices, True), (valid, True), (support, True))
        for vectors, weights in self._chunks(block, fixed_features, arguments, query_chunk, use_checkpoint):
            outputs.append(vectors)
            if compute_capacity:
                mass = mass + weights
        capacity = fixed_features.new_zeros((), dtype=torch.float32)
        if compute_capacity:
            if indices.shape[-1] < moving_features.shape[1] and indices.stride(1) == 0:
                selected_ids = indices[:, 0].long()
                selected_mass = mass.gather(1, selected_ids)
                expected = support.sum(1, keepdim=True) / selected_ids.shape[1]
                capacity = torch.relu(selected_mass / expected.clamp_min(1e-6) - 1).square().mean()
            else:
                capacity = torch.relu(mass - 1).square().mean()
        return torch.cat(outputs, 1).float(), capacity


class MatchingRound(nn.Module):
    """One extra matching round: cross-attention, then a residual update of the fixed features with the message.

    The update's last layer starts at zero, so the stage begins as the one-round model and learns the second look.
    """

    def __init__(self, d_feat, n_heads, position_bias, position_hidden, normalize_position):
        super().__init__()
        self.attention = BipartiteAttentionQKV(d_feat, n_heads, position_bias, position_hidden, normalize_position)
        self.update = nn.Sequential(nn.Linear(2 * d_feat, d_feat), nn.SiLU(), nn.Linear(d_feat, d_feat))
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def forward(self, fixed_features, moving_features, points, indices, valid, query_chunk, use_checkpoint,
                spatial_scale, moving_support):
        message = self.attention.messages(fixed_features, moving_features, points, points, indices, valid,
                                          query_chunk, use_checkpoint, spatial_scale, moving_support)
        return fixed_features + self.update(torch.cat((fixed_features, message.to(fixed_features.dtype)), -1))
