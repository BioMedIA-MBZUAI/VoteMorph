"""Export the data of the paper's multi-level and attention figures for one test pair.

Runs a trained VoteMorph checkpoint on one pair, as infer_votemorph.py does, and writes one .npz with 2-D slices:
  - images and labels: fixed, moving, fixed_mask, fixed_labels, moving_labels
  - per level: moving image and labels warped by the cumulative field, the level's residual displacement and the
    cumulative displacement (in-plane components, voxels)
  - per level: one fixed node on the slice, its candidates with the head-averaged attention weights, the expected
    match, and the correspondence of the final field; and the normalized attention entropy of every node of one level
    on the slice

Attention is recorded by wrapping BipartiteAttentionQKV._weights of the loaded model; the model code is unchanged and
the prediction is the same as in inference.

    python export_figure_data.py --checkpoint <run>/training/best.pt --root-dir <data> \
        --test-pairs-json <data>/registration_test.json --pair 3 --device cuda:0
Default output: figure_export.npz next to the checkpoint's training folder.

Coordinates: the slice is taken along --axis at --slice (default: the lattice plane of the coarsest level nearest the
middle, so every level has nodes on it). Points are (row, column) in the slice. For levels after the first, the
candidates live on the moving image warped by the preceding levels; they are mapped back to the original moving image
with x + U_{l-1}(x), so all points can be drawn on the moving image.
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import default_collate

from configuration_data import ModelConfig
from votemorph_cli import inference_parser
from model import make_model
from model.utils import integrate_svf, warp_moving_with_dense_field
from pair_selection import check_disjoint, evaluation_directories, select_pairs
from registration_common import autocast_context, move_batch, model_forward, read_checkpoint, setup_runtime
from registration_data import RegistrationPairs


class AttentionRecorder:
    """Keeps, per level, the entropy of every fixed node and the attention of the fixed nodes on one plane."""

    def __init__(self, axis, plane_of):
        self.axis, self.plane_of = axis, plane_of     # plane_of(stride) -> slice index of that level's lattice plane
        self.level, self.stride, self.levels = None, None, {}

    def wrap(self, cross):
        original = type(cross)._weights

        def recorded(module, queries, keys, fixed_points, moving_points, indices, valid, *rest, **kw):
            weights, neighbours = original(module, queries, keys, fixed_points, moving_points, indices, valid, *rest, **kw)
            self.record(weights, neighbours, fixed_points, valid)
            return weights, neighbours
        cross._weights = recorded.__get__(cross)

    def record(self, weights, neighbours, fixed_points, valid):
        with torch.no_grad():
            mean = weights.float().mean(-1)[0]                            # [n, k], head average as in the model
            count = valid[0].sum(-1).float()
            entropy = -(mean * mean.clamp_min(1e-12).log()).sum(-1) / count.clamp_min(2).log()
            points = fixed_points[0].float()
            on_plane = points[:, self.axis] == self.plane_of(self.stride)
            store = self.levels.setdefault(self.level, dict(stride=self.stride, points=[], entropy=[], weights=[],
                                                            candidates=[], valid=[]))
            store['points'].append(points[on_plane].cpu())
            store['entropy'].append(entropy[on_plane].cpu())
            store['weights'].append(mean[on_plane].cpu())
            store['candidates'].append(neighbours[0][on_plane].float().cpu())
            store['valid'].append(valid[0][on_plane].cpu())

    def finish(self):
        return {name: {key: (torch.cat(value).numpy() if isinstance(value, list) else value) for key, value in store.items()}
                for name, store in self.levels.items()}


def sample(field, points):
    """Trilinear sample of a [3, I, J, K] numpy field at [n, 3] voxel points."""
    return np.stack([ndimage.map_coordinates(c, points.T, order=1, mode='nearest') for c in field], axis=1)


def in_plane(axis):
    return [a for a in range(3) if a != axis]


def node_attention(level, index, previous, final, axis):
    """Attention of one plane node, projected on the slice: candidates sharing an in-plane position are merged."""
    keep = in_plane(axis)
    p = level['points'][index]
    valid = level['valid'][index]
    cand, w = level['candidates'][index][valid], level['weights'][index][valid]
    expected = (w[:, None] * cand).sum(0) / max(w.sum(), 1e-12)
    to_moving = ((lambda x: np.atleast_2d(x)) if previous is None
                 else (lambda x: np.atleast_2d(x) + sample(previous, np.atleast_2d(x))))
    mapped = to_moving(cand)
    groups = {}
    for position, value, weight in zip(cand[:, keep], mapped[:, keep], w):
        g = groups.setdefault(tuple(np.round(position, 3)), [0.0, np.zeros(2)])
        g[0] += weight
        g[1] += weight * value
    weights = np.array([g[0] for g in groups.values()])
    positions = np.array([g[1] / max(g[0], 1e-12) for g in groups.values()])
    radius = float(np.linalg.norm(cand[:, keep] - p[keep], axis=1).max())
    return dict(node=p[keep], candidates=positions, weights=weights, expected=to_moving(expected)[0][keep],
                centre=to_moving(p)[0][keep], target=(p + final[(slice(None), *p.astype(int))])[keep],
                radius=radius, entropy=float(level['entropy'][index]))


def choose_node(level, mask_slice, axis, request=None):
    """Requested in-plane (row, column), snapped to the lattice; else the lowest-entropy node well inside the mask."""
    keep = in_plane(axis)
    points = level['points'][:, keep]
    if request is not None:
        return int(np.argmin(np.linalg.norm(points - np.asarray(request, float), axis=1)))
    inner = ndimage.binary_erosion(mask_slice, iterations=3 * level['stride'])
    inside = inner[points[:, 0].astype(int), points[:, 1].astype(int)] & level['valid'].all(1)
    if not inside.any():
        inside = mask_slice[points[:, 0].astype(int), points[:, 1].astype(int)]
    entropy = np.where(inside, level['entropy'], np.inf)
    return int(np.argmin(entropy))


def entropy_map(level, shape, mask_slice, axis):
    """Entropy of each plane node, filled over its lattice cell (nearest node)."""
    keep = in_plane(axis)
    s = level['stride']
    grid = np.full((-(-shape[0] // s), -(-shape[1] // s)), np.nan, np.float32)
    rc = (level['points'][:, keep] / s).astype(int)
    grid[rc[:, 0], rc[:, 1]] = level['entropy']
    rows = np.minimum(np.round(np.arange(shape[0]) / s).astype(int), grid.shape[0] - 1)
    cols = np.minimum(np.round(np.arange(shape[1]) / s).astype(int), grid.shape[1] - 1)
    out = grid[rows][:, cols]
    out[~mask_slice] = np.nan
    return out


def main(argv=None):
    parser = inference_parser()
    parser.description = __doc__.split('\n')[0]
    parser.add_argument('--pair', type=int, default=0, help='index of the pair in the selected manifest')
    parser.add_argument('--axis', type=int, default=1, choices=(0, 1, 2), help='slice axis of the exported 2-D data')
    parser.add_argument('--slice', type=int, help='slice index (default: coarsest lattice plane nearest the middle)')
    parser.add_argument('--node', type=float, nargs=2, metavar=('ROW', 'COL'),
                        help='in-plane position of the node shown at every level (default: lowest entropy inside the mask)')
    parser.add_argument('--entropy-level', type=int, default=1, help='level index of the entropy map (default: 1, fine)')
    parser.add_argument('--output', type=Path, help='output .npz (default: <checkpoint folder>/../figure_export.npz)')
    args = parser.parse_args(argv)

    payload = read_checkpoint(args.checkpoint)
    config = payload['config']
    explicit = set(getattr(args, 'explicit_options', []))
    for name, value in config.get('data', {}).items():
        if '--' + name.replace('_', '-') not in explicit:
            setattr(args, name, value)
    model_config = ModelConfig(**config['model'])
    if args.query_chunk is not None:
        model_config.query_chunk = args.query_chunk
        model_config.__post_init__()
    preprocessing = config['preprocessing']
    device, dtype, _ = setup_runtime(args, preprocessing['seed'])
    pairs = select_pairs(args, args.split, args.pairs_json, limit=args.limit)
    if not args.allow_training_subjects:
        check_disjoint(config['train_pairs'], pairs, 'Training/inference')
    if args.split == 'test':
        check_disjoint(config['val_pairs'], pairs, 'Validation/test')
        args = evaluation_directories(args, pairs)
    if not 0 <= args.pair < len(pairs):
        raise ValueError(f'--pair must be in [0, {len(pairs)})')
    dataset = RegistrationPairs(args, pairs[args.pair:args.pair + 1], preprocessing, require_labels=not args.without_labels)
    batch = move_batch(default_collate([dataset[0]]), device)

    model = make_model(model_config).to(device)
    model.load_state_dict(payload['state_dict'], strict=True)
    model.eval()
    levels = model_config.levels
    strides = [stride for _, stride, _ in levels]
    shape = tuple(batch['fixed'].shape[2:])
    coarsest = max(strides)
    index = args.slice if args.slice is not None else int(round(shape[args.axis] / 2 / coarsest)) * coarsest
    recorder = AttentionRecorder(args.axis, lambda stride: round(index / stride) * stride)
    for cross in model.cross_modules.values():
        recorder.wrap(cross)
    original_field = model._field

    def field_with_level(name, *rest, **kw):
        recorder.level, recorder.stride = name, dict((n, s) for n, s, _ in levels)[name]
        return original_field(name, *rest, **kw)
    model._field = field_with_level

    with torch.inference_mode(), autocast_context(device, dtype):
        prediction = model_forward(model, batch, False)
    with torch.inference_mode():
        totals = [u.float() for u in prediction['stage_displacements']]
        residuals = [integrate_svf(f, model_config.svf_steps) if model_config.model.endswith('_svf') else f.float()
                     for f in prediction['regularization_fields']]
        warped = [warp_moving_with_dense_field(batch['moving'].float(), u) for u in totals]
        warped_labels = ([warp_moving_with_dense_field(batch['moving_labels'].float(), u, mode='nearest') for u in totals]
                         if 'moving_labels' in batch else [])
    attention = recorder.finish()

    take = lambda volume: np.take(volume, index, axis=args.axis)
    keep = in_plane(args.axis)
    field_slice = lambda u: np.stack([take(u[0, a].cpu().numpy()) for a in keep])
    cpu = lambda t: t[0, 0].float().cpu().numpy()
    mask_slice = take(cpu(batch['fixed_mask']) > 0)
    totals_np = [u[0].cpu().numpy() for u in totals]
    out = dict(fixed=take(cpu(batch['fixed'])), moving=take(cpu(batch['moving'])), fixed_mask=mask_slice,
               strides=np.array(strides), ks=np.array([k for _, _, k in levels]),
               warped=np.stack([take(cpu(w)) for w in warped]),
               residual=np.stack([field_slice(u) for u in residuals]),
               cumulative=np.stack([field_slice(u) for u in totals]))
    if warped_labels:
        out.update(fixed_labels=take(cpu(batch['fixed_labels'])).astype(np.int16),
                   moving_labels=take(cpu(batch['moving_labels'])).astype(np.int16),
                   warped_labels=np.stack([take(cpu(w)) for w in warped_labels]).astype(np.int16))

    request = None if args.node is None else tuple(args.node)
    planes = []
    for li, (name, stride, k) in enumerate(levels):
        level = attention[name]
        chosen = choose_node(level, mask_slice, args.axis, request)
        if request is None and li == 0:          # later levels show the same place
            request = tuple(level['points'][chosen, keep])
        info = node_attention(level, chosen, totals_np[li - 1] if li else None, totals_np[-1], args.axis)
        for key, value in info.items():
            out[f'att{li}_{key}'] = np.asarray(value)
        planes.append(int(level['points'][0, args.axis]))
    entropy_level = levels[args.entropy_level][0]
    out['entropy'] = entropy_map(attention[entropy_level], out['fixed'].shape, mask_slice, args.axis)
    out['meta'] = np.array(json.dumps(dict(
        model=model_config.model, checkpoint=str(Path(args.checkpoint).resolve()), checkpoint_epoch=payload['epoch'],
        pair=pairs[args.pair], pair_index=args.pair, split=args.split, axis=args.axis, slice=index, planes=planes,
        level_names=[n for n, _, _ in levels], entropy_level=entropy_level,
        units='voxels; points are (row, column) of the slice; fields are in-plane components')))

    path = args.output or Path(args.checkpoint).resolve().parent.parent / 'figure_export.npz'
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    print(f'wrote {path} (slice {index} along axis {args.axis}; nodes on planes {planes})')
    return path


if __name__ == '__main__':
    main()
