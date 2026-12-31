import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .utils_edges import gather_nodes, masked_softmax


def mean_adjacency(indices, mask, nodes):
    batch = indices.shape[0]
    offsets = torch.arange(batch, device=indices.device).reshape(batch, 1, 1) * nodes
    rows = (torch.arange(nodes, device=indices.device).reshape(1, nodes, 1) + offsets).expand_as(indices)[mask]
    columns = (indices.long() + offsets)[mask]
    degrees = torch.bincount(rows, minlength=batch * nodes).clamp_min(1)
    values = 1.0 / degrees[rows].float()
    return torch.sparse_coo_tensor(torch.stack((rows, columns)), values,
                                   (batch * nodes, batch * nodes), device=indices.device).coalesce()


class GraphLayer(nn.Module):
    def __init__(self, channels, kind, heads=4, norm=False, geometry=True):
        super().__init__()
        self.kind, self.channels, self.heads = kind, channels, heads
        self.geometry = geometry
        self.norm = nn.LayerNorm(channels) if norm else nn.Identity()
        self.root = nn.Linear(channels, channels, bias=False)
        if kind != 'edgeconv':
            self.neighbour = nn.Linear(channels, channels)
        if kind == 'gated':
            self.gate = nn.Sequential(nn.Linear(2 * channels + (4 if geometry else 0), 16), nn.SiLU(), nn.Linear(16, 1))
        elif kind == 'gatv2':
            self.query = nn.Linear(channels, channels, bias=False)
            self.key = nn.Linear(channels, channels, bias=False)
            self.edge = nn.Linear(4, channels, bias=False) if geometry else None
            self.attention = nn.Parameter(torch.empty(heads, channels // heads))
            nn.init.xavier_uniform_(self.attention)
            self.output = nn.Linear(channels, channels)
        elif kind == 'edgeconv':
            self.edge_mlp = nn.Sequential(nn.Linear(2 * channels + (4 if geometry else 0), channels),
                                          nn.LeakyReLU(0.1), nn.Linear(channels, channels))

    def _edges(self, query, features, query_points, points, indices, valid, scale):
        neighbours = gather_nodes(features, indices)
        relative = (gather_nodes(points, indices).float() - query_points.float().unsqueeze(2)) / scale
        geometry = torch.cat((relative, relative.square().sum(-1, keepdim=True).sqrt()), -1)
        if self.kind == 'gated':
            entries = [query.unsqueeze(2).expand_as(neighbours), neighbours - query.unsqueeze(2)]
            if self.geometry:
                entries.append(geometry)
            logits = self.gate(torch.cat(entries, -1)).squeeze(-1)
            weights = masked_softmax(logits, valid, dim=2)
            message = (weights.unsqueeze(-1) * self.neighbour(neighbours).float()).sum(2)
        elif self.kind == 'gatv2':
            joined = self.query(query).unsqueeze(2) + self.key(neighbours)
            if self.edge is not None:
                joined = joined + self.edge(geometry)
            joined = F.leaky_relu(joined, .2).reshape(*indices.shape, self.heads, -1)
            logits = (joined.float() * self.attention.float()).sum(-1)
            weights = masked_softmax(logits, valid.unsqueeze(-1), dim=2)
            values = self.neighbour(neighbours).reshape(*indices.shape, self.heads, -1)
            message = self.output((weights.unsqueeze(-1) * values.float()).sum(2).flatten(-2))
        else:
            entries = [query.unsqueeze(2).expand_as(neighbours), neighbours - query.unsqueeze(2)]
            if self.geometry:
                entries.append(geometry)
            messages = self.edge_mlp(torch.cat(entries, -1)).float()
            message = messages.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(2)
            message = torch.where(valid.any(2, keepdim=True), message, torch.zeros_like(message))
        return F.relu(self.root(query) + message)

    def forward(self, features, points, indices, valid, scale, chunk_size, recompute, adjacency=None):
        features = self.norm(features)
        if self.kind == 'sage':
            def aggregate(value):
                with torch.autocast(value.device.type, enabled=False):
                    mean = torch.sparse.mm(adjacency, value.float().flatten(0, 1)).reshape_as(value)
                return F.relu(self.root(value) + self.neighbour(mean))
            return checkpoint(aggregate, features, use_reentrant=False) if recompute else aggregate(features)
        blocks = []
        for start in range(0, features.shape[1], chunk_size):
            stop = min(start + chunk_size, features.shape[1])
            arguments = (features[:, start:stop], features, points[:, start:stop], points,
                         indices[:, start:stop], valid[:, start:stop], scale)
            blocks.append(checkpoint(self._edges, *arguments, use_reentrant=False) if recompute else self._edges(*arguments))
        return torch.cat(blocks, 1)


class GraphStack(nn.Module):
    def __init__(self, channels, kind='sage', depth=2, heads=4, norm=False,
                 residual_scale=1.0, learnable_scale=False, geometry=True):
        super().__init__()
        self.kind = kind
        self.layers = nn.ModuleList([GraphLayer(channels, kind, heads, norm, geometry) for _ in range(depth)])
        scale = torch.tensor(float(residual_scale))
        if learnable_scale:
            self.residual_scale = nn.Parameter(scale)
        else:
            self.register_buffer('residual_scale', scale)

    def forward(self, features, points, indices, valid, scale=1.0, chunk_size=2048, use_checkpoint=True):
        recompute = use_checkpoint and self.training and torch.is_grad_enabled()
        adjacency = mean_adjacency(indices, valid, features.shape[1]) if self.kind == 'sage' else None
        hidden = features
        for layer in self.layers:
            hidden = layer(hidden, points, indices, valid, scale, chunk_size, recompute, adjacency)
        return features + self.residual_scale * hidden
