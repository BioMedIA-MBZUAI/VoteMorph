import copy
import importlib.util
import unittest

import numpy as np

TORCH_AVAILABLE = importlib.util.find_spec('torch') is not None
if TORCH_AVAILABLE:
    import torch
    from torch import nn
    from configuration_data import ModelConfig, LossConfig
    from model import make_model
    from model.intraGraph_model import GraphStack, mean_adjacency
    from model.utils_edges import neighbour_indices
    from model.utils import node_grid, cell_jacobian_penalty, warp_moving_with_dense_field
    from model.losses import RegistrationLoss, inverse_consistency, physical_energy, diffusion_energy


@unittest.skipUnless(TORCH_AVAILABLE, 'PyTorch is required for graph and gradient tests')
class GraphAblationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        torch.set_num_threads(1)
        self.points = node_grid((6, 6, 6), 2, torch.device('cpu'))
        idx, valid = neighbour_indices(self.points[0].numpy(), self.points[0].numpy(), 4, exclude_self=True)
        self.indices = torch.as_tensor(idx)[None]
        self.valid = torch.as_tensor(valid)[None]

    def test_directed_sparse_mean_matches_explicit_reference(self):
        nodes = self.points.shape[1]
        features = torch.randn(1, nodes, 8)
        adjacency = mean_adjacency(self.indices, self.valid, nodes)
        actual = torch.sparse.mm(adjacency, features[0])
        reference = torch.stack([features[0, self.indices[0, i].long()].mean(0) for i in range(nodes)])
        torch.testing.assert_close(actual, reference)

    def test_all_gnn_chunks_and_gradients_agree(self):
        for kind in ('sage', 'gated', 'gatv2', 'edgeconv'):
            with self.subTest(kind=kind):
                first = GraphStack(8, kind, 2, 2, norm=True, residual_scale=.1, learnable_scale=True)
                second = copy.deepcopy(first)
                features = torch.randn(1, self.points.shape[1], 8, requires_grad=True)
                reference_features = features.detach().clone().requires_grad_()
                actual = first(features, self.points, self.indices, self.valid, 2, 5, True)
                reference = second(reference_features, self.points, self.indices, self.valid, 2, 100, False)
                torch.testing.assert_close(actual, reference, atol=2e-6, rtol=1e-5)
                actual.square().sum().backward()
                reference.square().sum().backward()
                torch.testing.assert_close(features.grad, reference_features.grad, atol=3e-6, rtol=2e-5)
                for p, q in zip(first.parameters(), second.parameters()):
                    if p.grad is not None:
                        torch.testing.assert_close(p.grad, q.grad, atol=2e-5, rtol=3e-5)

    def test_gnn_empty_neighbours_remain_finite(self):
        for kind in ('sage', 'gated', 'gatv2', 'edgeconv'):
            module = GraphStack(8, kind, heads=2)
            features = torch.randn(1, self.points.shape[1], 8, requires_grad=True)
            result = module(features, self.points, self.indices, torch.zeros_like(self.valid), chunk_size=5)
            result.square().mean().backward()
            self.assertTrue(torch.isfinite(result).all())
            self.assertTrue(torch.isfinite(features.grad).all())

    def test_gnn_translation_invariance_and_geometry_switch(self):
        for kind in ('gated', 'gatv2', 'edgeconv'):
            module = GraphStack(8, kind, heads=2)
            features = torch.randn(1, self.points.shape[1], 8)
            first = module(features, self.points, self.indices, self.valid, use_checkpoint=False)
            second = module(features, self.points + 10, self.indices, self.valid, use_checkpoint=False)
            torch.testing.assert_close(first, second)
            no_geometry = GraphStack(8, kind, heads=2, geometry=False)
            first = no_geometry(features, self.points, self.indices, self.valid, use_checkpoint=False)
            second = no_geometry(features, self.points * 2, self.indices, self.valid, use_checkpoint=False)
            torch.testing.assert_close(first, second)

    def test_branch_and_level_weight_sharing(self):
        base = dict(model='votemorph_coarsetofinest_svf', feat_ch=8, base_ch=4, depth=2, heads=2, intra_gnn='gated')
        shared = make_model(ModelConfig(**base, share_gnn=True, gnn_per_level=True))
        self.assertIs(shared.gnn_for('fine', 'fixed'), shared.gnn_for('fine', 'moving'))
        self.assertIsNot(shared.gnn_for('fine', 'fixed'), shared.gnn_for('coarse', 'fixed'))
        separate = make_model(ModelConfig(**base, share_gnn=False, gnn_per_level=True))
        self.assertIsNot(separate.gnn_for('fine', 'fixed'), separate.gnn_for('fine', 'moving'))
        global_shared = make_model(ModelConfig(**base, share_gnn=True, gnn_per_level=False))
        self.assertIs(global_shared.gnn_for('fine', 'fixed'), global_shared.gnn_for('coarse', 'moving'))

    def test_pyramid_node_coordinates_follow_convolution_centres(self):
        config = ModelConfig(model='votemorph_coarsetofinest_disp', feat_ch=8, base_ch=4, depth=4,
                             heads=2, feature_mode='pyramid')
        model = make_model(config)
        class CoordinateEncoder(nn.Module):
            def forward(self, image, levels):
                results = []
                for level in levels:
                    shape = tuple((n + 2 ** level - 1) // (2 ** level) for n in image.shape[2:])
                    values = torch.arange(shape[0]).float() * 2 ** level
                    results.append(values.reshape(1, 1, -1, 1, 1).expand(1, 8, *shape))
                return tuple(results)
        model.enc = CoordinateEncoder()
        shape = (17, 19, 21)
        points = [node_grid(shape, stride, torch.device('cpu')) for _, stride, _ in config.levels]
        sampled = model._encode_and_sample(torch.zeros(1, 1, *shape), tuple(s for _, s, _ in config.levels), *points)
        for actual, position in zip(sampled, points):
            torch.testing.assert_close(actual[..., 0], position[..., 0], atol=2e-6, rtol=1e-5)

    def test_enhanced_three_stage_variants_backward(self):
        for kind in ('disp', 'svf'):
            config = ModelConfig(model='votemorph_coarsetofinest_' + kind, feat_ch=8, base_ch=4, depth=3,
                                 heads=2, fine_k=4, coarse_k=3, finer_k=4, intra_k=3, query_chunk=17,
                                 intra_gnn='gatv2', share_gnn=True, gnn_per_level=True, gnn_norm=True,
                                 gnn_residual_scale=.1, gnn_learnable_scale=True, feature_mode='pyramid',
                                 position_bias='mlp', normalize_position=True, mask_attention=True,
                                 match_uncertainty=True, separate_heads=True, separate_attention=True, svf_steps=2)
            model = make_model(config)
            fixed, moving = torch.rand(1, 1, 12, 14, 12), torch.rand(1, 1, 12, 14, 12)
            masks = torch.ones_like(fixed, dtype=torch.bool)
            masks[..., :2, :, :] = False
            batch = {'fixed': fixed, 'moving': moving, 'fixed_mask': masks, 'moving_mask': masks,
                     'fixed_labels': (fixed > .5).long(), 'moving_labels': (moving > .5).long(),
                     'affine': torch.eye(4)[None]}
            output = model(fixed, moving, fixed_mask=masks, moving_mask=masks)
            reverse = model(moving, fixed, fixed_mask=masks, moving_mask=masks)
            self.assertEqual(output['stage_names'], ['coarse', 'fine', 'finer'])
            self.assertEqual(len(output['stage_displacements']), 3)
            criterion = RegistrationLoss(LossConfig(lncc_window=3, lam_aux_sim=.2, lam_inverse=.01,
                                                    lam_cell_jac=.01, physical_regularization=True), 3, config.model)
            losses = criterion(output, batch, reverse)
            losses['total'].backward()
            for name, parameter in model.named_parameters():
                if parameter.grad is not None:
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            for stage in ('coarse', 'fine', 'finer'):
                self.assertGreater(float(model.head_modules[stage].mlp[-1].weight.grad.abs().sum()), 0)

    def test_inverse_and_physical_regularization(self):
        forward = torch.zeros(1, 3, 9, 10, 11)
        forward[:, 0] = .2
        reverse = -forward
        for mode in ('displacement', 'gradient'):
            self.assertLess(float(inverse_consistency(forward, reverse, mode, 2)), 1e-10)
        random = torch.randn_like(forward) * .1
        torch.testing.assert_close(physical_energy(random, torch.eye(4)[None]), diffusion_energy(random))
        constant = torch.ones_like(forward)
        self.assertEqual(float(cell_jacobian_penalty(constant)), 0)
        reflected = torch.zeros_like(forward)
        reflected[:, 0] = -2 * torch.arange(9)[:, None, None]
        reflected.requires_grad_()
        self.assertAlmostEqual(float(cell_jacobian_penalty(reflected)), 1)
        cell_jacobian_penalty(reflected).backward()
        self.assertTrue(torch.isfinite(reflected.grad).all())
