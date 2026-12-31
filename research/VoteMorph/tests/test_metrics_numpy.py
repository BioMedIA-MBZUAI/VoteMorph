import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from configuration_data import LossConfig, ModelConfig
from evaluation_metrics import deformation_scores, dice_scores, jacobian_numpy, warp_numpy
from pair_selection import check_disjoint, clean_pairs, select_pairs


class MetricTests(unittest.TestCase):
    def test_translation_has_unit_jacobian_including_boundaries(self):
        flow = np.zeros((3, 9, 11, 13), dtype=np.float32)
        flow[:] = np.array([2, -3, .5])[:, None, None, None]
        np.testing.assert_array_equal(jacobian_numpy(flow), 1)

    def test_affine_jacobian(self):
        grid = np.indices((9, 11, 13), dtype=np.float32)
        matrix = np.array([[1.2, .1, 0], [0, .9, -.1], [.05, 0, 1.1]], dtype=np.float32)
        flow = np.einsum('ab,bijk->aijk', matrix - np.eye(3), grid).astype(np.float32)
        np.testing.assert_allclose(jacobian_numpy(flow), np.linalg.det(matrix), atol=2e-6)

    def test_reflection_is_detected(self):
        flow = np.zeros((3, 8, 9, 10), dtype=np.float32)
        flow[0] = -2 * np.arange(8)[:, None, None]
        metrics = deformation_scores(jacobian_numpy(flow), np.ones(flow.shape[1:], dtype=bool))
        self.assertEqual(metrics['nonpositive_jacobian'], 1.0)
        self.assertIsNone(metrics['log_jacobian_std_positive'])

    def test_warp_axes_and_identity(self):
        grid = np.indices((9, 11, 13), dtype=np.float32)
        image = grid[0] + 10 * grid[1] + 100 * grid[2]
        flow = np.zeros_like(grid)
        np.testing.assert_array_equal(warp_numpy(image, flow), image)
        for axis, scale in enumerate((1, 10, 100)):
            flow[:] = 0
            flow[axis] = 1
            np.testing.assert_allclose(warp_numpy(image, flow)[1:-2, 1:-2, 1:-2],
                                       image[1:-2, 1:-2, 1:-2] + scale)

    def test_composition_order_on_analytic_image(self):
        grid = np.indices((20, 20, 20), dtype=np.float32)
        coarse, fine = np.zeros_like(grid), np.zeros_like(grid)
        coarse[0] = .1 * grid[0]
        fine[0] = 1
        composite = fine + np.stack([warp_numpy(component, fine, mode='nearest') for component in coarse])
        sequential = warp_numpy(warp_numpy(grid[0], coarse), fine)
        np.testing.assert_allclose(warp_numpy(grid[0], composite)[2:-4, 2:-4, 2:-4],
                                   sequential[2:-4, 2:-4, 2:-4], atol=2e-6)

    def test_dice_ignores_empty_classes(self):
        prediction = np.array([0, 1, 1, 2])
        target = np.array([0, 1, 2, 2])
        mean, scores = dice_scores(prediction, target, 4)
        self.assertAlmostEqual(mean, 2 / 3)
        self.assertTrue(np.isnan(scores[-1]))
        mean, _ = dice_scores(np.zeros(4), np.zeros(4), 4)
        self.assertIsNone(mean)

    def test_dice_rejects_invalid_labels(self):
        with self.assertRaises(ValueError):
            dice_scores(np.array([0, .2]), np.array([0, 1]), 3)


class PairAndConfigTests(unittest.TestCase):
    def test_subject_overlap_rejected(self):
        with self.assertRaises(ValueError):
            check_disjoint([{'fixed': 'a', 'moving': 'b'}], [{'fixed': 'b', 'moving': 'c'}], 'test')

    def test_duplicate_pairs_rejected(self):
        with self.assertRaises(ValueError):
            clean_pairs([{'fixed': 'a', 'moving': 'b'}] * 2)

    def test_pair_limit_does_not_silently_shrink(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'pairs.json'
            path.write_text('[{"fixed": "a", "moving": "b"}]')
            with self.assertRaises(ValueError):
                select_pairs(SimpleNamespace(), 'val', str(path), limit=2)

    def test_adjacent_training_uses_the_explicit_training_list(self):
        import json
        with tempfile.TemporaryDirectory() as temporary:
            data = {'training': [{'image': f'subject_{value:04d}.nii.gz'} for value in (1, 2, 3, 4)],
                    'registration_val': [{'fixed': 'subject_0005.nii.gz', 'moving': 'subject_0006.nii.gz'}]}
            (Path(temporary) / 'data.json').write_text(json.dumps(data))
            args = SimpleNamespace(root_dir=temporary, dataset_json='data.json', train_pair_source='adjacent')
            pairs = select_pairs(args, 'train')
            self.assertEqual(len(pairs), 3)
            check_disjoint(pairs, select_pairs(args, 'val'), 'train/val')

    def test_level_configuration(self):
        for suffix in ('disp', 'svf'):
            self.assertEqual([item[0] for item in ModelConfig(model='votemorph_' + suffix).levels], ['fine'])
            self.assertEqual([item[0] for item in ModelConfig(model='votemorph_coarsetofine_' + suffix).levels], ['coarse', 'fine'])
            self.assertEqual([item[0] for item in ModelConfig(model='votemorph_coarsetofinest_' + suffix).levels], ['coarse', 'fine', 'finer'])
        with self.assertRaises(ValueError):
            ModelConfig(model='votemorph_coarsetofine_svf', coarse_stride=4, fine_stride=4)

    def test_zero_loss_rejected(self):
        with self.assertRaises(ValueError):
            LossConfig(lam_sim=0, lam_aux_sim=0, lam_diff=0, lam_bend=0, lam_jac=0, lam_cap=0, lam_dice=0)


if __name__ == '__main__':
    unittest.main()
