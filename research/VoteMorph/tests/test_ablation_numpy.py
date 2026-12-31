import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from configuration_data import ModelConfig, LossConfig, MODEL_NAMES, GNN_NAMES
from evaluation_metrics import cell_deformation_scores, jacobian_numpy
from pair_selection import select_pairs


class CellGeometryTests(unittest.TestCase):
    def test_cell_identity_translation_reflection(self):
        flow = np.zeros((3, 7, 8, 9), dtype=np.float32)
        flow[:] = np.array([3, -2, 1])[:, None, None, None]
        scores = cell_deformation_scores(flow, np.ones(flow.shape[1:], bool))
        self.assertEqual(scores['cell_fold_fraction'], 0)
        self.assertEqual(scores['cell_jacobian_min'], 1)
        flow[:] = 0
        flow[0] = -2 * np.arange(7)[:, None, None]
        scores = cell_deformation_scores(flow)
        self.assertEqual(scores['cell_fold_fraction'], 1)
        self.assertEqual(scores['tetrahedron_nonpositive_fraction'], 1)
        self.assertEqual(scores['cell_jacobian_min'], -1)

    def test_affine_tetrahedra(self):
        grid = np.indices((7, 8, 9), dtype=np.float64)
        affine = np.array([[1.2, .3, .1], [.2, .8, .1], [0, -.1, 1.1]])
        flow = np.einsum('ab,bijk->aijk', affine - np.eye(3), grid)
        scores = cell_deformation_scores(flow)
        self.assertAlmostEqual(scores['cell_jacobian_min'], np.linalg.det(affine), places=10)
        self.assertEqual(scores['cell_fold_fraction'], 0)

    def test_cell_folds_missed_by_interior_central_differences(self):
        flow = np.zeros((3, 10, 5, 5), dtype=float)
        flow[0] = (.8 * (-1.) ** np.arange(10))[:, None, None]
        self.assertTrue((jacobian_numpy(flow)[1:-1] > 0).all())
        self.assertGreater(cell_deformation_scores(flow)['cell_fold_fraction'], 0)

    def test_invalid_shapes_and_empty_roi(self):
        with self.assertRaises(ValueError):
            cell_deformation_scores(np.zeros((3, 1, 4, 4)))
        values = cell_deformation_scores(np.zeros((3, 4, 4, 4)), np.zeros((4, 4, 4), bool))
        self.assertIsNone(values['cell_fold_fraction_brain'])


class GenericConfigTests(unittest.TestCase):
    def test_cli_boolean_ablation_and_stage_knn_controls(self):
        from dataclasses import fields
        from votemorph_cli import training_parser, inference_parser
        args = training_parser().parse_args(['--model', 'votemorph_coarsetofinest_disp', '--share-gnn', '--no-share-gnn',
                                             '--no-gnn-per-level', '--intra-gnn', 'gatv2', '--prealign', 'none',
                                             '--coarse-intra-k', '8', '--fine-intra-k', '12', '--finer-intra-k', '16'])
        config = ModelConfig(**{field.name: getattr(args, field.name) for field in fields(ModelConfig)})
        self.assertFalse(config.share_gnn)
        self.assertFalse(config.gnn_per_level)
        self.assertEqual([config.coarse_intra_k, config.fine_intra_k, config.finer_intra_k], [8, 12, 16])
        self.assertEqual(args.prealign, 'none')
        self.assertEqual(inference_parser().parse_args(['--checkpoint', 'best.pt']).split, 'val')
        with self.assertRaises(ValueError):
            ModelConfig(fine_intra_k=-1)

    def test_all_variants_and_gnns(self):
        for name in MODEL_NAMES:
            for gnn in GNN_NAMES:
                config = ModelConfig(model=name, intra_gnn=gnn, share_gnn=True)
                self.assertEqual(config.levels[-1][0], 'finer' if 'finest' in name else 'fine')
        for options in ({'intra_gnn': 'invalid'}, {'position_bias': 'invalid'}, {'gnn_depth': 0},
                        {'feature_mode': 'invalid'}, {'gnn_residual_scale': -1},
                        {'model': 'votemorph_coarsetofinest_disp', 'finer_stride': 4}):
            with self.assertRaises(ValueError):
                ModelConfig(**options)

    def test_new_loss_options(self):
        LossConfig(lam_aux_sim=.1, lam_cell_jac=.1, lam_inverse=.1, inverse_mode='gradient')
        for options in ({'lam_inverse': -1}, {'inverse_mode': 'invalid'}, {'aux_sim_scale': 0}, {'inverse_border': -1}):
            with self.assertRaises(ValueError):
                LossConfig(**options)

    def test_generic_default_registration_pairs(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest = {'training': [{'image': 'unused.nii.gz'}],
                        'registration_train': [{'fixed': 'alpha.nii.gz', 'moving': 'beta.nii.gz'}]}
            Path(temporary, 'dataset.json').write_text(json.dumps(manifest))
            args = SimpleNamespace(root_dir=temporary, dataset_json='dataset.json')
            self.assertEqual(select_pairs(args, 'train'), manifest['registration_train'])
