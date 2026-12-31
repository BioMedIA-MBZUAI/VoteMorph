import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import expm
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree


TORCH_AVAILABLE = importlib.util.find_spec('torch') is not None
if TORCH_AVAILABLE:
    import torch
    from configuration_data import ModelConfig
    from model import make_model
    from model.utils import (compose_displacements, dense_field_from_ctrlgrid_bspline,
                             dense_field_from_nodes_rbf, integrate_svf, mm_disp_to_vox_disp,
                             node_grid, nodes_to_ctrlgrid)


def grid(shape):
    return np.indices(shape, dtype=np.float64)


def affine_field(matrix, translation, shape):
    center = (np.asarray(shape) - 1) / 2
    points = grid(shape) - center[:, None, None, None]
    return np.einsum('ij,jxyz->ixyz', matrix - np.eye(3), points) + np.asarray(translation)[:, None, None, None]


def homogeneous(matrix, translation):
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = matrix, translation
    return result


def compose_reference(first, second):
    locations = grid(first.shape[1:]) + first
    return first + np.stack([map_coordinates(component, locations, order=1, mode='nearest', prefilter=False)
                             for component in second])


def integrate_reference(velocity, steps):
    result = velocity / 2 ** steps
    for _ in range(steps):
        result = compose_reference(result, result)
    return result


def spline_reference(coefficients, shape, step):
    coordinates = grid(shape) / np.asarray(step)[:, None, None, None]
    return np.stack([map_coordinates(component, coordinates, order=3, mode='nearest', prefilter=False)
                     for component in coefficients])


def truncated_gaussian(points, values, queries, k, sigma):
    distance, index = cKDTree(points).query(queries, k=k)
    distance, index = distance.reshape(len(queries), k), index.reshape(len(queries), k)
    logits = -distance ** 2 / (2 * sigma ** 2)
    weights = np.exp(logits - logits.max(1, keepdims=True))
    weights /= weights.sum(1, keepdims=True)
    return np.sum(weights * values[index], axis=1)


def fixtures():
    return [homogeneous(np.array([[1, .05, 0], [0, 1, .03], [.02, 0, 1]]), [.1, -.1, .05]),
            homogeneous(np.array([[1, 0, .02], [.04, 1, 0], [0, .03, 1]]), [-.1, .2, .1]),
            homogeneous(np.array([[1, -.02, .01], [.01, 1, 0], [0, -.02, 1]]), [.15, .05, -.1])]


class MathematicalReferenceTests(unittest.TestCase):
    def test_two_and_three_stage_noncommuting_affine_composition(self):
        shape = (15, 17, 19)
        cumulative = None
        matrix = np.eye(4)
        for stage in fixtures():
            residual = affine_field(stage[:3, :3], stage[:3, 3], shape)
            cumulative = residual if cumulative is None else compose_reference(residual, cumulative)
            matrix = matrix @ stage
            expected = affine_field(matrix[:3, :3], matrix[:3, 3], shape)
            np.testing.assert_allclose(cumulative[:, 3:-3, 3:-3, 3:-3], expected[:, 3:-3, 3:-3, 3:-3], atol=1e-12)
        first, second, _ = fixtures()
        self.assertGreater(np.max(np.abs(first @ second - second @ first)), .001)

    def test_affine_svf_matches_scaled_euler_matrix_power(self):
        shape = (17, 19, 21)
        generator = np.zeros((4, 4))
        generator[:3, :3] = [[.03, .01, 0], [0, -.02, .01], [.005, 0, .02]]
        generator[:3, 3] = [.05, -.04, .03]
        velocity = affine_field(np.eye(3) + generator[:3, :3], generator[:3, 3], shape)
        errors = []
        true = expm(generator)
        exact = affine_field(true[:3, :3], true[:3, 3], shape)
        for steps in (0, 3, 7):
            actual = integrate_reference(velocity, steps)
            finite = np.linalg.matrix_power(np.eye(4) + generator / 2 ** steps, 2 ** steps)
            expected = affine_field(finite[:3, :3], finite[:3, 3], shape)
            interior = (slice(None), slice(4, -4), slice(4, -4), slice(4, -4))
            np.testing.assert_allclose(actual[interior], expected[interior], atol=1e-10)
            errors.append(np.max(np.abs(actual[interior] - exact[interior])))
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])
        self.assertLess(errors[-1], 5e-5)

    def test_bspline_constant_and_affine_reproduction(self):
        shape, step = (21, 22, 23), (4, 4, 4)
        coefficients = np.ones((3, 6, 6, 6)) * np.array([.2, -.4, .7])[:, None, None, None]
        np.testing.assert_allclose(spline_reference(coefficients, shape, step),
                                   np.broadcast_to(np.array([.2, -.4, .7])[:, None, None, None], (3, *shape)), atol=1e-14)
        nodes = grid((6, 6, 6)) * 4
        coefficients = np.einsum('ij,jxyz->ixyz', np.array([[.1, .2, 0], [0, .1, -.1], [.2, 0, .1]]), nodes)
        actual = spline_reference(coefficients, shape, step)
        expected = np.einsum('ij,jxyz->ixyz', np.array([[.1, .2, 0], [0, .1, -.1], [.2, 0, .1]]), grid(shape))
        np.testing.assert_allclose(actual[:, 4:17, 4:17, 4:17], expected[:, 4:17, 4:17, 4:17], atol=1e-13)
        self.assertGreater(np.max(np.abs(actual[:, 0] - expected[:, 0])), .01)

    def test_bspline_coefficients_are_not_nodal_samples(self):
        coefficients = np.zeros((3, 5, 5, 5))
        coefficients[0, 2, 2, 2] = 1
        actual = spline_reference(coefficients, (17, 17, 17), (4, 4, 4))
        self.assertAlmostEqual(actual[0, 8, 8, 8], (2 / 3) ** 3, places=12)
        self.assertNotEqual(actual[0, 8, 8, 8], coefficients[0, 2, 2, 2])

    def test_truncated_gaussian_can_jump_when_neighbours_change(self):
        points = np.array([[0., 0, 0], [2, 0, 0], [4, 0, 0]])
        values = np.array([0., 1, 2])
        for epsilon in (1e-4, 1e-8):
            queries = np.array([[2 - epsilon, 0, 0], [2 + epsilon, 0, 0]])
            sampled = truncated_gaussian(points, values, queries, 2, 1)
            self.assertGreater(sampled[1] - sampled[0], .23)


@unittest.skipUnless(TORCH_AVAILABLE, 'PyTorch is required to execute production geometry and gradients')
class ProductionGeometryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(53)

    def test_spline_against_scipy_and_coefficient_finite_difference(self):
        shape, step = (9, 11, 13), (4, 4, 4)
        coefficients = torch.randn(1, 3, 3, 3, 4, requires_grad=True)
        actual = dense_field_from_ctrlgrid_bspline(coefficients, shape, step)
        expected = spline_reference(coefficients.detach().numpy()[0], shape, step)
        np.testing.assert_allclose(actual.detach().numpy()[0], expected, atol=2e-6, rtol=2e-5)
        probe = torch.randn_like(actual)
        (actual * probe).mean().backward()
        index = (0, 1, 1, 1, 2)
        epsilon = .01
        plus, minus = coefficients.detach().clone(), coefficients.detach().clone()
        plus[index] += epsilon
        minus[index] -= epsilon
        finite = ((dense_field_from_ctrlgrid_bspline(plus, shape, step) * probe).mean() -
                  (dense_field_from_ctrlgrid_bspline(minus, shape, step) * probe).mean()) / (2 * epsilon)
        torch.testing.assert_close(coefficients.grad[index], finite, atol=2e-6, rtol=2e-3)

    def test_regular_lattice_order_and_physical_vector_units(self):
        shape, stride = (13, 15, 17), 4
        points = node_grid(shape, stride, torch.device('cpu'))
        coefficients = points * torch.tensor([.1, -.2, .3])
        controls, steps = nodes_to_ctrlgrid(coefficients, points, shape, stride)
        expected = points.reshape(1, 4, 4, 5, 3).permute(0, 4, 1, 2, 3) * torch.tensor([.1, -.2, .3]).reshape(1, 3, 1, 1, 1)
        torch.testing.assert_close(controls, expected)
        self.assertEqual(steps, (4, 4, 4))
        affine = torch.tensor([[[0., -2, 0, 7], [1.5, 0, 0, -3], [0, 0, 3, 5], [0, 0, 0, 1]]])
        voxels = torch.tensor([[[1., -2, .5]]]).expand(1, points.shape[1], 3)
        physical = torch.einsum('bij,bnj->bni', affine[:, :3, :3], voxels)
        converted = mm_disp_to_vox_disp(physical, affine)
        torch.testing.assert_close(converted, voxels)
        lattice, steps = nodes_to_ctrlgrid(converted, points, shape, stride)
        dense = dense_field_from_ctrlgrid_bspline(lattice, shape, steps)
        torch.testing.assert_close(dense, voxels[:, :1].transpose(1, 2).reshape(1, 3, 1, 1, 1).expand_as(dense))

    def test_svf_affine_integration_and_negative_velocity_inverse(self):
        shape = (17, 19, 21)
        generator = np.zeros((4, 4))
        generator[:3, :3] = [[.02, .01, 0], [0, -.01, 0], [.01, 0, .01]]
        generator[:3, 3] = [.04, -.03, .02]
        velocity = torch.from_numpy(affine_field(np.eye(3) + generator[:3, :3], generator[:3, 3], shape)).float()[None].requires_grad_()
        result = integrate_svf(velocity, 7, True)
        finite = np.linalg.matrix_power(np.eye(4) + generator / 128, 128)
        expected = affine_field(finite[:3, :3], finite[:3, 3], shape)
        np.testing.assert_allclose(result.detach().numpy()[0, :, 4:-4, 4:-4, 4:-4], expected[:, 4:-4, 4:-4, 4:-4], atol=3e-6)
        reverse = integrate_svf(-velocity, 7)
        residual = compose_displacements(result, reverse)
        self.assertLess(float(residual[..., 4:-4, 4:-4, 4:-4].detach().abs().max()), 5e-5)
        result[..., 4:-4, 4:-4, 4:-4].square().mean().backward()
        self.assertTrue(torch.isfinite(velocity.grad).all())
        self.assertGreater(float(velocity.grad.abs().sum()), 0)

    def test_all_stage_orchestrators_against_affine_matrix_products(self):
        shape = (17, 19, 21)
        for suffix in ('disp', 'svf'):
            for prefix, count in (('', 1), ('coarsetofine_', 2), ('coarsetofinest_', 3)):
                name = 'votemorph_' + prefix + suffix
                config = ModelConfig(model=name, feat_ch=8, base_ch=4, depth=2, heads=2, svf_steps=4)
                model = make_model(config)
                stages = [affine_field(matrix[:3, :3], matrix[:3, 3], shape) for matrix in fixtures()[:count]]
                tensors = [torch.from_numpy(field).float()[None] for field in stages]
                def features(image, positions, strides):
                    return tuple(torch.zeros(1, points.shape[1], 8) for points in positions)
                def predict(stage, *args):
                    index = [level[0] for level in config.levels].index(stage)
                    return tensors[index], torch.tensor(0.)
                image = torch.rand(1, 1, *shape)
                with patch.object(model, '_features', side_effect=features), patch.object(model, '_field', side_effect=predict):
                    output = model(image, image)
                cumulative = np.eye(4)
                for index, stage in enumerate(fixtures()[:count]):
                    if suffix == 'svf':
                        stage = np.linalg.matrix_power(np.eye(4) + (stage - np.eye(4)) / 16, 16)
                    cumulative = cumulative @ stage
                    expected = affine_field(cumulative[:3, :3], cumulative[:3, 3], shape)
                    np.testing.assert_allclose(output['stage_displacements'][index].detach().numpy()[0, :, 4:-4, 4:-4, 4:-4],
                                               expected[:, 4:-4, 4:-4, 4:-4], atol=2e-5, rtol=1e-4)
                torch.testing.assert_close(output['U_dense'], output['stage_displacements'][-1])

    def test_rbf_matches_normalized_gaussian_reference(self):
        shape, stride = (9, 10, 11), 4
        positions = node_grid(shape, stride, torch.device('cpu'))
        vectors = torch.randn(1, positions.shape[1], 3, requires_grad=True)
        result = dense_field_from_nodes_rbf(positions, vectors, shape, k=4, sigma=2, chunk_size=31, use_checkpoint=True)
        queries = grid(shape).reshape(3, -1).T
        expected = np.stack([truncated_gaussian(positions.numpy()[0], vectors.detach().numpy()[0, :, axis], queries, 4, 2)
                             for axis in range(3)]).reshape(3, *shape)
        np.testing.assert_allclose(result.detach().numpy()[0], expected, atol=2e-6, rtol=2e-5)
        result.square().mean().backward()
        self.assertTrue(torch.isfinite(vectors.grad).all())


if __name__ == '__main__':
    unittest.main()
