import copy
import importlib.util
import itertools
import unittest
from unittest.mock import patch

import numpy as np


TORCH_AVAILABLE = importlib.util.find_spec('torch') is not None
if TORCH_AVAILABLE:
    import torch
    import torch.nn.functional as F
    from configuration_data import LossConfig, MODEL_NAMES, ModelConfig
    from model import make_model
    from model.bipartiteAttentionQKV_model import BipartiteAttentionQKV
    from model.displacementHead_model import DisplacementHead
    from model.losses import RegistrationLoss, bending_energy, diffusion_energy, warped_dice_loss
    from model.unet_model import UNet3DFeat
    from model.utils import (compose_displacements, dense_field_from_ctrlgrid_bspline, integrate_svf,
                             jacobian_determinant, node_grid, sample_feats, warp_moving_with_dense_field)
    from model.utils_edges import gather_nodes, neighbour_indices


@unittest.skipUnless(TORCH_AVAILABLE, 'PyTorch is not installed')
class GeometryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_identity_and_translation(self):
        image = torch.rand(1, 1, 9, 11, 13)
        flow = torch.zeros(1, 3, 9, 11, 13)
        torch.testing.assert_close(warp_moving_with_dense_field(image, flow), image, atol=2e-6, rtol=1e-5)
        flow[:, 0], flow[:, 1], flow[:, 2] = 2, -3, .5
        torch.testing.assert_close(jacobian_determinant(flow), torch.ones(1, 9, 11, 13))
        self.assertEqual(float(diffusion_energy(flow)), 0)
        self.assertEqual(float(bending_energy(flow)), 0)

    def test_separable_bspline_matches_64_neighbour_reference(self):
        control = torch.randn(1, 3, 3, 4, 3, requires_grad=True)
        shape, step = (7, 9, 8), (3, 3, 3)
        actual = dense_field_from_ctrlgrid_bspline(control, shape, step)
        reference = np.zeros((1, 3, *shape), dtype=np.float64)
        values = control.detach().numpy()
        def weights(t):
            return np.array([(1-t)**3, 3*t**3-6*t*t+4, -3*t**3+3*t*t+3*t+1, t**3]) / 6
        for index in np.ndindex(shape):
            coordinate = np.array(index) / step
            cell = np.floor(coordinate).astype(int)
            basis = [weights(t) for t in coordinate - cell]
            for offset in itertools.product(range(4), repeat=3):
                where = np.clip(cell - 1 + offset, 0, np.array(control.shape[2:]) - 1)
                weight = np.prod([basis[axis][offset[axis]] for axis in range(3)])
                reference[(0, slice(None), *index)] += values[(0, slice(None), *where)] * weight
        np.testing.assert_allclose(actual.detach().numpy(), reference, atol=1e-6, rtol=1e-5)
        actual.square().mean().backward()
        self.assertTrue(torch.isfinite(control.grad).all())

    def test_bspline_constant_field_at_boundaries(self):
        control = torch.ones(1, 3, 2, 2, 2) * 2.5
        output = dense_field_from_ctrlgrid_bspline(control, (9, 11, 13), (8, 8, 8))
        torch.testing.assert_close(output, torch.full_like(output, 2.5))

    def test_svf_translation_and_gradient(self):
        velocity = torch.full((1, 3, 9, 10, 11), .25, requires_grad=True)
        result = integrate_svf(velocity, 7, True)
        torch.testing.assert_close(result, velocity)
        result.square().mean().backward()
        self.assertTrue(torch.isfinite(velocity.grad).all())

    def test_composition_matches_sequential_warp_on_linear_image(self):
        image = torch.arange(20).reshape(1, 1, 20, 1, 1).float().expand(1, 1, 20, 18, 16)
        coarse = torch.zeros(1, 3, 20, 18, 16)
        coarse[:, 0] = .1 * image[:, 0]
        fine = torch.zeros_like(coarse)
        fine[:, 0] = 1
        composed = compose_displacements(fine, coarse)
        first = warp_moving_with_dense_field(image, composed)
        second = warp_moving_with_dense_field(warp_moving_with_dense_field(image, coarse), fine)
        torch.testing.assert_close(first[..., 2:-4, 2:-4, 2:-4], second[..., 2:-4, 2:-4, 2:-4], atol=2e-6, rtol=1e-5)

    def test_feature_sampling_on_reduced_grid(self):
        shape = (13, 15, 17)
        feature = torch.arange(shape[0]).reshape(1, 1, shape[0], 1, 1).float().expand(1, 1, *shape)
        reduced = F.interpolate(feature, size=(7, 8, 9), mode='trilinear', align_corners=True)
        positions = node_grid(shape, 3, torch.device('cpu'))
        sampled = sample_feats(reduced, positions, shape)
        torch.testing.assert_close(sampled[..., 0], positions[..., 0], atol=2e-6, rtol=1e-5)


@unittest.skipUnless(TORCH_AVAILABLE, 'PyTorch is not installed')
class SparseAndFeatureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        torch.set_num_threads(1)

    def test_sparse_matches_dense_outputs_capacity_and_gradients(self):
        attention = BipartiteAttentionQKV(8, 2)
        head = DisplacementHead(8)
        reference_attention, reference_head = copy.deepcopy(attention), copy.deepcopy(head)
        fixed = torch.randn(2, 7, 8, requires_grad=True)
        moving = torch.randn(2, 9, 8, requires_grad=True)
        pf, pm = torch.randn(2, 7, 3), torch.randn(2, 9, 3)
        indices = torch.stack([torch.stack([torch.randperm(9)[:4] for _ in range(7)]) for _ in range(2)])
        valid = torch.ones_like(indices, dtype=torch.bool)
        actual, capacity = attention(fixed, moving, pf, pm, indices, valid, head, query_chunk=3, use_checkpoint=True)
        rf = fixed.detach().clone().requires_grad_()
        rm = moving.detach().clone().requires_grad_()
        q = reference_attention._split(reference_attention.Wq(rf)).permute(0, 2, 1, 3)
        k = reference_attention._split(reference_attention.Wk(rm)).permute(0, 2, 3, 1)
        v = reference_attention._split(reference_attention.Wv(rm)).permute(0, 2, 1, 3)
        score = (q @ k) * reference_attention.scale
        score = score + reference_attention.rel_bias(pm[:, None] - pf[:, :, None]).permute(0, 3, 1, 2)
        mask = torch.zeros(2, 7, 9, dtype=torch.bool).scatter(2, indices, True)
        weights = score.masked_fill(~mask[:, None], -torch.inf).softmax(-1)
        message = (weights @ v).permute(0, 2, 1, 3).reshape(2, 7, 8)
        expected_points = weights.mean(1) @ pm
        expected = reference_head(rf, reference_attention.Wo(message), expected_points - pf)
        expected_capacity = torch.relu(weights.mean(1).sum(1) - 1).square().mean()
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-4)
        torch.testing.assert_close(capacity, expected_capacity, atol=2e-6, rtol=1e-4)
        (actual.square().sum() + capacity).backward()
        (expected.square().sum() + expected_capacity).backward()
        torch.testing.assert_close(fixed.grad, rf.grad, atol=3e-6, rtol=2e-4)
        torch.testing.assert_close(moving.grad, rm.grad, atol=3e-6, rtol=2e-4)
        for first, second in zip(attention.parameters(), reference_attention.parameters()):
            torch.testing.assert_close(first.grad, second.grad, atol=3e-6, rtol=2e-4)

    def test_empty_neighbour_rows_are_finite(self):
        attention = BipartiteAttentionQKV(8, 2)
        head = DisplacementHead(8)
        features = torch.randn(1, 5, 8, requires_grad=True)
        points = torch.randn(1, 5, 3)
        indices = torch.zeros(1, 5, 3, dtype=torch.long)
        valid = torch.zeros_like(indices, dtype=torch.bool)
        vectors, capacity = attention(features, features, points, points, indices, valid, head, query_chunk=2)
        (vectors.square().mean() + capacity).backward()
        self.assertTrue(torch.isfinite(vectors).all())
        self.assertTrue(torch.isfinite(features.grad).all())

    def test_flat_gather_has_correct_batch_offsets(self):
        values = torch.arange(2 * 5 * 3).reshape(2, 5, 3).float().requires_grad_()
        indices = torch.tensor([[[0, 4], [2, 1]], [[3, 1], [0, 4]]])
        result = gather_nodes(values, indices)
        torch.testing.assert_close(result[1, 0, 0], values[1, 3])
        result.sum().backward()
        self.assertEqual(values.grad.shape, values.shape)

    def test_fpn_projection_before_resize_is_equivalent(self):
        network = UNet3DFeat(feat_ch=8, base_ch=4, depth=4)
        features = [torch.randn(1, 4, 12, 14, 10), torch.randn(1, 8, 6, 7, 5), torch.randn(1, 16, 3, 4, 3)]
        reference = network.fpn_proj(torch.cat([F.interpolate(f, size=features[0].shape[2:], mode='trilinear', align_corners=True)
                                                for f in features], dim=1))
        torch.testing.assert_close(network.fuse_pyramid(features), reference, atol=2e-6, rtol=1e-5)

    def test_radius_fallback(self):
        fixed, moving = np.array([[100, 0, 0]]), np.array([[0, 0, 0], [1, 0, 0]])
        indices, mask = neighbour_indices(fixed, moving, 2, radius=.1)
        self.assertEqual(indices[0, 0], 1)
        self.assertEqual(mask.sum(), 1)


@unittest.skipUnless(TORCH_AVAILABLE, 'PyTorch is not installed')
class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(1)

    def test_all_variants_forward_backward_and_levels(self):
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                config = ModelConfig(model=name, feat_ch=8, base_ch=4, depth=2, heads=2,
                                     fine_k=4, coarse_k=3, query_chunk=7, svf_steps=3)
                model = make_model(config).train()
                fixed, moving = torch.rand(1, 1, 12, 14, 10), torch.rand(1, 1, 12, 14, 10)
                batch = {'fixed': fixed, 'moving': moving, 'fixed_mask': torch.ones_like(fixed, dtype=torch.bool),
                         'fixed_labels': (fixed > .5).long(), 'moving_labels': (moving > .5).long()}
                criterion = RegistrationLoss(LossConfig(lncc_window=3, dice_chunk=1), 3, name)
                calls = []
                hook = model.enc.register_forward_hook(lambda *args: calls.append(1))
                output = model(fixed, moving)
                expected_levels = len(config.levels)
                self.assertEqual(output['level_count'], expected_levels)
                self.assertEqual(len(calls), expected_levels + 1)
                hook.remove()
                self.assertEqual(tuple(output['U_dense'].shape), (1, 3, 12, 14, 10))
                self.assertTrue(torch.isfinite(output['U_dense']).all())
                terms = criterion(output, batch)
                self.assertTrue(torch.isfinite(terms['total']))
                terms['total'].backward()
                self.assertTrue(all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters()))
                self.assertGreater(float(model.enc.enc[0].conv1.weight.grad.abs().sum()), 0)
                self.assertGreater(float(model.head.mlp[-1].weight.grad.abs().sum()), 0)

    def test_inference_cache_can_be_reused_for_training(self):
        model = make_model(ModelConfig(model='votemorph_disp', feat_ch=8, base_ch=4, depth=2, heads=2, fine_k=4))
        image = torch.rand(1, 1, 12, 14, 10)
        with torch.inference_mode():
            model.eval()(image, image)
        model.train()(image, image)['U_dense'].square().mean().backward()

    def test_physical_sage_radius_rbf_path(self):
        config = ModelConfig(model='votemorph_coarsetofine_svf', feat_ch=8, base_ch=4,
                             depth=2, heads=2, fine_k=4, coarse_k=3, query_chunk=7,
                             use_mm=True, intra_gnn='sage', gnn_branches='both',
                             intra_k=3, interpolator='rbf', rbf_k=4, edge_mode='radius',
                             edge_radius=.01, svf_steps=2)
        model = make_model(config).train()
        image = torch.rand(1, 1, 12, 14, 10)
        affine = torch.tensor([[[0., -1.5, 0., 12.], [1.25, 0., 0., -8.], [0., 0., 2., 3.], [0., 0., 0., 1.]]])
        output = model(image, image.flip(-1), affine)
        output['U_dense'].square().mean().backward()
        self.assertTrue(torch.isfinite(output['U_dense']).all())
        self.assertTrue(torch.isfinite(model.head.mlp[-1].weight.grad).all())

    def test_chunked_dice_matches_all_classes_and_gradients(self):
        field = (torch.rand(1, 3, 8, 9, 10) * .2).requires_grad_()
        reference = field.detach().clone().requires_grad_()
        moving, fixed = torch.randint(0, 4, (1, 1, 8, 9, 10)), torch.randint(0, 4, (1, 1, 8, 9, 10))
        first = warped_dice_loss(field, moving, fixed, 5, chunk_size=1)
        second = warped_dice_loss(reference, moving, fixed, 5, chunk_size=4, use_checkpoint=False)
        torch.testing.assert_close(first, second)
        first.backward()
        second.backward()
        torch.testing.assert_close(field.grad, reference.grad, atol=1e-6, rtol=1e-4)


if __name__ == '__main__':
    unittest.main()
