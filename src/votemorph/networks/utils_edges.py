from collections import OrderedDict

import numpy as np
import torch
from scipy.spatial import cKDTree


def neighbour_indices(fixed, moving, k, radius=None, exclude_self=False):
    fixed = np.asarray(fixed, dtype=np.float64)
    moving = np.asarray(moving, dtype=np.float64)
    if len(moving) < 1 or k < 1:
        raise ValueError('A graph needs moving nodes and positive k')
    if exclude_self and len(moving) < 2:
        return np.zeros((len(fixed), 1), dtype=np.int32), np.zeros((len(fixed), 1), dtype=bool)
    effective = min(k, len(moving) - int(exclude_self))
    query_k = effective + int(exclude_self)
    tree = cKDTree(moving)
    indices = np.empty((len(fixed), effective), dtype=np.int32)
    valid = np.empty_like(indices, dtype=bool)
    for start in range(0, len(fixed), 16384):
        stop = min(start + 16384, len(fixed))
        distance, found = tree.query(fixed[start:stop], k=query_k, workers=-1)   # all CPU cores; the result does not depend on the worker count
        found = np.asarray(found).reshape(-1, query_k)
        distance = np.asarray(distance).reshape(-1, query_k)
        if exclude_self:
            keep = found != np.arange(start, stop)[:, None]
            order = np.argsort(~keep, axis=1, kind='stable')[:, :effective]
            found = np.take_along_axis(found, order, axis=1)
            distance = np.take_along_axis(distance, order, axis=1)
        accepted = np.ones_like(found, dtype=bool) if radius is None else distance <= radius
        if not exclude_self:
            empty = ~accepted.any(axis=1)
            accepted[empty, 0] = True
        indices[start:stop] = found
        valid[start:stop] = accepted
    return indices, valid


class NeighbourCache:
    def __init__(self, max_entries=4):
        self.max_entries = max_entries
        self.values = OrderedDict()

    def get(self, key, points, k, radius=None, exclude_self=False):
        full_key = (key, k, radius, exclude_self, str(points.device))
        if full_key not in self.values:
            coordinates = points.detach().float().cpu().numpy()
            indices, valid = neighbour_indices(coordinates, coordinates, k, radius, exclude_self)
            with torch.inference_mode(False):
                self.values[full_key] = (
                    torch.as_tensor(indices, device=points.device),
                    torch.as_tensor(valid, device=points.device),
                )
            if len(self.values) > self.max_entries:
                self.values.popitem(last=False)
        self.values.move_to_end(full_key)
        return self.values[full_key]

    def clear(self):
        self.values.clear()


def gather_nodes(values, indices):
    batch, nodes = values.shape[:2]
    offsets = torch.arange(batch, device=values.device).reshape(batch, 1, 1) * nodes
    flat_indices = indices.long() + offsets
    return values.reshape(batch * nodes, *values.shape[2:])[flat_indices]


def masked_softmax(logits, valid, dim):
    with torch.autocast(logits.device.type, enabled=False):
        nonempty = valid.any(dim=dim, keepdim=True)
        scores = logits.float().masked_fill(~valid, -torch.inf)
        scores = torch.where(nonempty, scores, torch.zeros_like(scores))
        return scores.softmax(dim=dim) * valid
