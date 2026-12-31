import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from configuration_data import ModelConfig
from .bipartiteAttentionQKV_model import BipartiteAttentionQKV, MatchingRound
from .displacementHead_model import DisplacementHead
from .intraGraph_model import GraphStack
from .refineHead_model import RefineHead
from .unet_model import UNet3DFeat
from .utils import (compose_displacements, dense_field_from_ctrlgrid_bspline, dense_field_from_ctrlgrid_linear,
                    dense_field_from_nodes_rbf, integrate_svf, mm_disp_to_vox_disp,
                    node_grid, nodes_to_ctrlgrid, sample_feats, warp_moving_with_dense_field)
from .utils_edges import NeighbourCache, gather_nodes


class NodeFusion(nn.Module):
    """Small 3D CNN on the node lattice: a residual correction of each node vector from its neighbours' vectors and
    features. The last layer starts at zero, so the stage begins as the unfused model."""

    def __init__(self, d_feat, channels=32):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(d_feat + 3, channels, 3, padding=1), nn.GroupNorm(4, channels), nn.SiLU(),
                                 nn.Conv3d(channels, channels, 3, padding=1), nn.GroupNorm(4, channels), nn.SiLU(),
                                 nn.Conv3d(channels, 3, 3, padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, vectors, features, lattice):
        grid = torch.cat((vectors.to(features.dtype), features), -1).transpose(1, 2).reshape(vectors.shape[0], -1, *lattice)
        return self.net(grid).flatten(2).transpose(1, 2).float()


class VoteMorphBase(nn.Module):
    variant = None

    def __init__(self, config=None, **options):
        super().__init__()
        if config is not None and options:
            raise ValueError('Pass a configuration or keyword options, not both')
        config = ModelConfig(model=self.variant, **options) if config is None else config
        config = ModelConfig(**config) if isinstance(config, dict) else config
        if config.model != self.variant:
            raise ValueError(f'{type(self).__name__} cannot construct {config.model}')
        self.config = config
        self.enc = UNet3DFeat(feat_ch=config.feat_ch, base_ch=config.base_ch, depth=config.depth,
                             norm=config.norm, use_fpn=config.use_fpn, feature_mode=config.feature_mode)
        stages = [name for name, _, _ in config.levels]
        self.cross_modules = nn.ModuleDict({name: BipartiteAttentionQKV(
            config.feat_ch, config.heads, config.position_bias, config.position_hidden,
            config.normalize_position, config.match_uncertainty, head_offsets=config.head_offsets,
            cosine_scores=config.coarse_scores == 'cosine' and (name == stages[0] or not config.separate_attention))
            for name in (stages if config.separate_attention else ['shared'])})
        self.head_modules = nn.ModuleDict({name: DisplacementHead(config.feat_ch, config.head_hidden,
            max_magnitude=config.max_node_magnitude, uncertainty=config.match_uncertainty,
            offset_channels=self.cross.offset_channels, inputs=config.head_inputs, mode=config.head_mode)
            for name in (stages if config.separate_heads else ['shared'])})
        # Extra matching rounds before the final attention of a stage (match_rounds - 1 per stage).
        self.round_modules = nn.ModuleDict({name: nn.ModuleList([MatchingRound(
            config.feat_ch, config.heads, config.position_bias, config.position_hidden, config.normalize_position)
            for _ in range(config.match_rounds - 1)])
            for name in (stages if config.separate_attention else ['shared'])} if config.match_rounds > 1 else {})
        fused = [] if config.stage_fusion == 'none' else stages[:1] if config.stage_fusion == 'coarse' else stages
        self.fusion_modules = nn.ModuleDict({name: NodeFusion(config.feat_ch, config.fusion_ch) for name in fused})
        self.refine = RefineHead(config.refine_ch, config.norm) if config.refine_head == 'cnn' else None
        # Later refinement passes reuse self.refine unless each pass gets its own head (refine_share False).
        self.refine_extra = nn.ModuleList([RefineHead(config.refine_ch, config.norm) for _ in range(config.refine_rounds - 1)]
                                          if self.refine is not None and not config.refine_share else [])
        self.gnn_modules = nn.ModuleDict()
        if config.intra_gnn != 'none':
            branches = ['fixed', 'moving'] if config.gnn_branches == 'both' else [config.gnn_branches]
            if config.share_gnn:
                branches = ['shared']
            for level in (stages if config.gnn_per_level else ['shared']):
                for branch in branches:
                    self.gnn_modules[level + '_' + branch] = GraphStack(
                        config.feat_ch, config.intra_gnn, config.gnn_depth, config.heads, config.gnn_norm,
                        config.gnn_residual_scale, config.gnn_learnable_scale, config.gnn_geometry)
        self.neighbours = NeighbourCache(max_entries=12)

    @property
    def head(self):
        return next(iter(self.head_modules.values()))

    @property
    def cross(self):
        return next(iter(self.cross_modules.values()))

    def gnn_for(self, level, branch):
        c = self.config
        if c.intra_gnn == 'none' or c.gnn_branches not in ('both', branch):
            return None
        key = (level if c.gnn_per_level else 'shared') + '_' + ('shared' if c.share_gnn else branch)
        return self.gnn_modules[key]

    def clear_geometry_cache(self):
        self.neighbours.clear()

    def _encode_and_sample(self, image, strides, *positions):
        c, native_shape = self.config, image.shape[2:]
        if c.feature_scale != 1:
            target = tuple(max(2, math.ceil(n / c.feature_scale)) for n in native_shape)
            image = F.interpolate(image, size=target, mode='trilinear', align_corners=True)
        if c.feature_mode == 'pyramid':
            levels = tuple(min(c.depth - 1, max(0, math.floor(math.log2(max(1, stride / c.feature_scale))))) for stride in strides)
            features = self.enc(image, levels)
            factor = image.new_tensor([(small - 1) / (large - 1) for small, large in zip(image.shape[2:], native_shape)])
            return tuple(sample_feats(feature, points * factor / (2 ** level))
                         for feature, points, level in zip(features, positions, levels))
        features = self.enc(image)
        lengths = [points.shape[1] for points in positions]
        points = positions[0] if len(positions) == 1 else torch.cat(positions, 1)
        return sample_feats(features, points, native_shape).split(lengths, dim=1)

    def _features(self, image, positions, strides):
        args = (image, tuple(strides), *positions)
        if self.config.feature_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(self._encode_and_sample, *args, use_reentrant=False)
        return self._encode_and_sample(*args)

    def _graph(self, points, affine, shape, stride, k, intra=False):
        indices, masks = [], []
        for index in range(points.shape[0]):
            basis = tuple(affine[index, :3, :3].detach().cpu().flatten().tolist()) if self.config.use_mm else ()
            key = (tuple(shape), stride, basis)
            radius = self.config.edge_radius if self.config.edge_mode == 'radius' and not intra else None
            idx, valid = self.neighbours.get(key, points[index], k, radius, exclude_self=intra)
            indices.append(idx)
            masks.append(valid)
        return torch.stack(indices), torch.stack(masks)

    def _field(self, name, fixed_features, moving_features, voxel_points, affine, shape, stride, k,
               compute_capacity, fixed_mask, moving_mask):
        c = self.config
        with torch.autocast(fixed_features.device.type, enabled=False):
            points = torch.einsum('bij,bnj->bni', affine[:, :3, :3].float(), voxel_points) if c.use_mm else voxel_points
        spatial_scale = float(stride)
        if c.use_mm:
            spatial_scale *= float(torch.linalg.vector_norm(affine[0, :3, :3].float(), dim=0).mean().detach())
        dense = c.cross_connectivity == 'dense' and (c.dense_levels == 'all' or name == c.levels[0][0])
        if dense:
            selected = (voxel_points[0].remainder(c.dense_key_stride) == 0).all(-1) if c.dense_key_stride else torch.ones(points.shape[1], device=points.device, dtype=torch.bool)
            key_ids = selected.nonzero().flatten()
            if not 0 < key_ids.numel() <= c.dense_max_keys:
                raise ValueError(f'Dense graph has {key_ids.numel()} keys, limit {c.dense_max_keys}; increase dense-key-stride or explicitly raise dense-max-keys')
            indices = key_ids[None, None].expand(points.shape[0], points.shape[1], -1)
            valid = torch.ones(1, 1, 1, device=points.device, dtype=torch.bool).expand_as(indices)
        else:
            indices, valid = self._graph(points, affine, shape, stride, k)
        fixed_support = moving_support = None
        if c.mask_attention:
            fixed_support = sample_feats(fixed_mask.float(), voxel_points)[..., 0] > .5
            moving_support = sample_feats(moving_mask.float(), voxel_points)[..., 0] > .5
            if dense and not moving_support[:, key_ids].any(dim=1).all():
                raise ValueError('No sampled dense key lies in the moving brain mask; reduce dense-key-stride')
            # Cross-image support is applied inside each attention chunk, including dense graphs.
        fixed_gnn, moving_gnn = self.gnn_for(name, 'fixed'), self.gnn_for(name, 'moving')
        if fixed_gnn is not None or moving_gnn is not None:
            intra_k = getattr(c, name + '_intra_k') or c.intra_k
            own_indices, own_valid = self._graph(points, affine, shape, stride, intra_k, intra=True)
            for branch, gnn, features, support in (('fixed', fixed_gnn, fixed_features, fixed_support),
                                                    ('moving', moving_gnn, moving_features, moving_support)):
                if gnn is None:
                    continue
                mask = own_valid if support is None else own_valid & gather_nodes(support.unsqueeze(-1), own_indices)[..., 0]
                output = gnn(features, points, own_indices, mask, spatial_scale, c.query_chunk, c.attention_checkpoint)
                if branch == 'fixed':
                    fixed_features = output
                else:
                    moving_features = output
        coarse = name == c.levels[0][0]
        if coarse and c.coarse_dropout and self.training:
            fixed_features = F.dropout(fixed_features, c.coarse_dropout)
            moving_features = F.dropout(moving_features, c.coarse_dropout)
        cross = self.cross_modules[name if c.separate_attention else 'shared']
        head = self.head_modules[name if c.separate_heads else 'shared']
        # Chunk size is compute-only. Small candidate sets (the stride-1 stage) take proportionally more nodes per chunk.
        chunk = (min(c.query_chunk, max(1, c.attention_edge_budget // indices.shape[-1])) if dense
                 else c.query_chunk * max(1, 32 // indices.shape[-1]))
        if c.match_rounds > 1:
            for matching_round in self.round_modules[name if c.separate_attention else 'shared']:
                fixed_features = matching_round(fixed_features, moving_features, points, indices, valid, chunk,
                                                c.attention_checkpoint, spatial_scale, moving_support)
        direct_units = c.head_mode == 'direct' and c.normalize_position   # the matched offsets are in stride units
        vectors, capacity = cross(fixed_features, moving_features, points, points, indices, valid, head, chunk,
                                  c.attention_checkpoint, compute_capacity, spatial_scale, fixed_support, moving_support,
                                  cosine=coarse and c.coarse_scores == 'cosine',
                                  weight_dropout=c.coarse_dropout if coarse else 0.0)
        if name in self.fusion_modules:
            # Neighbourhood fusion on the regular node lattice, in stride units so every stage sees the same scale.
            lattice = tuple(math.ceil(n / stride) for n in shape)
            unit = 1.0 if c.head_scale_output or direct_units else spatial_scale
            vectors = vectors + unit * self.fusion_modules[name](vectors / unit, fixed_features, lattice)
        if c.head_scale_output or direct_units:
            vectors = vectors * spatial_scale   # the head predicted in stride units (same units as its normalised offset inputs)
        if c.use_mm:
            vectors = mm_disp_to_vox_disp(vectors, affine)
        if stride == 1:
            field = nodes_to_ctrlgrid(vectors, voxel_points, shape, stride)[0].float()   # one node per voxel: the nodes are the field
        elif c.interpolator == 'bspline':
            controls, step = nodes_to_ctrlgrid(vectors, voxel_points, shape, stride)
            args = (controls, shape, step)
            interpolate = dense_field_from_ctrlgrid_linear if name == 'finer' and c.finer_interpolator == 'linear' else dense_field_from_ctrlgrid_bspline
            field = (checkpoint(interpolate, *args, use_reentrant=False)
                     if c.geometry_checkpoint and self.training and torch.is_grad_enabled()
                     else interpolate(*args))
        else:
            field = dense_field_from_nodes_rbf(voxel_points, vectors, shape, c.rbf_k, c.rbf_sigma,
                                               use_checkpoint=c.geometry_checkpoint and self.training)
        return field, capacity

    def forward(self, If, Im, affine_fixed=None, affine_moving=None, compute_capacity=None,
                fixed_mask=None, moving_mask=None):
        if If.shape != Im.shape or If.ndim != 5 or If.shape[1] != 1 or min(If.shape[2:]) < 2:
            raise ValueError('Expected fixed and prealigned moving [B,1,I,J,K] images on a common grid')
        c = self.config
        batch, shape = If.shape[0], If.shape[2:]
        if affine_fixed is None:
            if c.use_mm:
                raise ValueError('Physical graph coordinates require the fixed affine')
            affine_fixed = torch.eye(4, device=If.device)[None].expand(batch, -1, -1)
        if affine_moving is not None and not torch.allclose(affine_moving, affine_fixed, atol=1e-4, rtol=0):
            raise ValueError('Prealign moving data onto the fixed grid')
        if c.mask_attention and (fixed_mask is None or moving_mask is None):
            raise ValueError('mask_attention requires both prealigned brain masks')
        for mask in (fixed_mask, moving_mask):
            if mask is not None and mask.shape != If.shape:
                raise ValueError('Brain masks must have the same tensor shape as the images')
        compute_capacity = self.training if compute_capacity is None else compute_capacity
        levels = c.levels
        positions = [node_grid(shape, stride, If.device).expand(batch, -1, -1) for _, stride, _ in levels]
        fixed_features = self._features(If, positions, [stride for _, stride, _ in levels])
        moving_features = self._features(Im, [positions[0]], [levels[0][1]])[0]
        regularization_fields, capacities, stage_displacements = [], [], []
        total, velocities = None, {}
        for index, (name, stride, k) in enumerate(levels):
            stage_mask = moving_mask
            if index:
                warped = warp_moving_with_dense_field(Im, total)
                moving_features = self._features(warped, [positions[index]], [stride])[0]
                if c.mask_attention:
                    stage_mask = warp_moving_with_dense_field(moving_mask.float(), total, mode='nearest', padding_mode='zeros') > .5
            field, capacity = self._field(name, fixed_features[index], moving_features, positions[index],
                                          affine_fixed, shape, stride, k, compute_capacity, fixed_mask, stage_mask)
            regularization_fields.append(field)
            capacities.append(capacity)
            displacement = field
            if self.variant.endswith('_svf'):
                displacement = integrate_svf(field, c.svf_steps, c.geometry_checkpoint and self.training)
                velocities[name + '_velocity'] = field
            total = displacement if total is None else compose_displacements(displacement, total)
            stage_displacements.append(total)
        for index in range(c.refine_rounds if self.refine is not None else 0):
            # Dense residual at native resolution on top of the graph field, composed like one more stage. A later
            # pass (refine_rounds > 1) sees the moving image warped by the field that includes the earlier passes.
            head = self.refine_extra[index - 1] if index and len(self.refine_extra) else self.refine
            name = 'refine' if index == 0 else f'refine{index + 1}'
            inputs = (If, warp_moving_with_dense_field(Im, total), total)
            field = (checkpoint(head, *inputs, use_reentrant=False)
                     if c.feature_checkpoint and self.training and torch.is_grad_enabled() else head(*inputs)).float()
            regularization_fields.append(field)
            displacement = field
            if self.variant.endswith('_svf'):
                displacement = integrate_svf(field, c.svf_steps, c.geometry_checkpoint and self.training)
                velocities[name + '_velocity'] = field
            total = compose_displacements(displacement, total)
            stage_displacements.append(total)
        result = {'U_dense': total, 'Im_warp': warp_moving_with_dense_field(Im, total),
                  'regularization_fields': regularization_fields, 'capacity': sum(capacities) / len(capacities),
                  'stage_displacements': stage_displacements, 'stage_names': c.stage_names,
                  'coarse_displacement': stage_displacements[0] if len(stage_displacements) > 1 else None,
                  'level_count': len(stage_displacements), **velocities}
        if self.variant == 'votemorph_svf':
            result['V_dense'] = velocities['fine_velocity']
        return result

    def inverse_displacement(self, output):
        """Displacement of the inverse of a predicted map (used by symmetric inference); SVF models only.

        The prediction is phi = phi_1 o phi_2 o ... o phi_S with phi_s = exp(v_s), so its inverse is
        exp(-v_S) o ... o exp(-v_1): every stage velocity is negated, integrated and composed in the opposite order.
        On trained OASIS fields the residual of this inverse is about 0.02 voxel. A displacement model has no
        velocities, and inverting its field by fixed-point iteration diverges on real fields (8% folded voxels on
        OASIS), so it is refused.
        """
        if not self.variant.endswith('_svf'):
            raise ValueError('Symmetric inference needs an SVF model: a displacement field has no exact inverse')
        inverse = None
        for name in output['stage_names']:
            stage = integrate_svf(-output[name + '_velocity'].float(), self.config.svf_steps)
            inverse = stage if inverse is None else compose_displacements(inverse, stage)
        return inverse
