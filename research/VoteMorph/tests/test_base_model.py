"""Tests of the 2026-11 base model: per-head offsets, matching rounds, linear and stride-1 stages, the dense
refinement head, augmentation, symmetric inference helpers, legacy checkpoints and the fast label mapping."""
import unittest

import numpy as np
import torch

from configuration_data import COMPUTE_ONLY_FIELDS, LEGACY_MODEL_FIELDS, LossConfig, ModelConfig
from model import make_model
from model.bipartiteAttentionQKV_model import BipartiteAttentionQKV, MatchingRound
from model.displacementHead_model import DisplacementHead
from model.losses import RegistrationLoss
from model.utils import (dense_field_from_ctrlgrid_bspline, dense_field_from_ctrlgrid_linear, invert_displacement,
                         compose_displacements, node_grid, nodes_to_ctrlgrid)

SMALL = dict(feature_mode='pyramid', feature_scale=1, base_ch=4, feat_ch=8, depth=2, heads=2, norm='group',
             coarse_k=4, fine_k=6, finer_k=4, intra_k=3, query_chunk=64, svf_steps=3,
             normalize_position=True, mask_attention=True)


def volume(shape=(16, 16, 16)):
    torch.manual_seed(0)
    fixed, moving = torch.rand(1, 1, *shape), torch.rand(1, 1, *shape)
    mask = torch.ones(1, 1, *shape, dtype=torch.bool)
    return fixed, moving, mask


class PerHeadOffsetTests(unittest.TestCase):
    def test_mean_of_head_votes_is_the_mean_offset(self):
        torch.manual_seed(1)
        nodes, k, heads = 11, 5, 2
        fixed, moving = torch.randn(1, nodes, 8), torch.randn(1, nodes, 8)
        points = torch.rand(1, nodes, 3) * 10
        indices = torch.randint(0, nodes, (1, nodes, k))
        valid = torch.rand(1, nodes, k) > .2
        valid[0, 0] = False                                   # a node without candidates votes zero
        captured = {}

        class Capture(torch.nn.Module):
            def __init__(self, key):
                super().__init__(); self.key = key
            def forward(self, fixed_features, message, offsets, uncertainty=None):
                captured[self.key] = offsets
                return offsets[..., :3]

        mean = BipartiteAttentionQKV(8, heads, position_bias='mlp', normalize_position=True, head_offsets='mean').eval()
        per_head = BipartiteAttentionQKV(8, heads, position_bias='mlp', normalize_position=True, head_offsets='per_head').eval()
        per_head.load_state_dict(mean.state_dict())
        self.assertEqual((mean.offset_channels, per_head.offset_channels), (3, 4 * heads))
        mean(fixed, moving, points, points, indices, valid, Capture('mean'), query_chunk=64, use_checkpoint=False, spatial_scale=2.0)
        per_head(fixed, moving, points, points, indices, valid, Capture('heads'), query_chunk=64, use_checkpoint=False, spatial_scale=2.0)
        votes, confidence = captured['heads'][..., :3 * heads].reshape(1, nodes, heads, 3), captured['heads'][..., 3 * heads:]
        torch.testing.assert_close(votes.mean(2), captured['mean'], atol=1e-5, rtol=1e-5)
        self.assertTrue(((confidence >= 0) & (confidence <= 1)).all())
        self.assertTrue((captured['heads'][0, 0] == 0).all())

    def test_head_input_width(self):
        head = DisplacementHead(8, hidden=16, uncertainty=True, offset_channels=8)
        self.assertEqual(head.mlp[0].in_features, 2 * 8 + 8 + 3)
        self.assertEqual(head.mlp[2].in_features, 16)

    def test_matching_round_starts_as_identity(self):
        torch.manual_seed(2)
        nodes = 9
        features, other = torch.randn(1, nodes, 8), torch.randn(1, nodes, 8)
        points = torch.rand(1, nodes, 3)
        indices = torch.randint(0, nodes, (1, nodes, 4)); valid = torch.ones(1, nodes, 4, dtype=torch.bool)
        matching_round = MatchingRound(8, 2, 'mlp', 16, True)
        updated = matching_round(features, other, points, indices, valid, 4, False, 1.0, None)
        torch.testing.assert_close(updated, features)
        torch.nn.init.normal_(matching_round.update[-1].weight)
        self.assertFalse(torch.allclose(matching_round(features, other, points, indices, valid, 4, False, 1.0, None), features))


class FieldTests(unittest.TestCase):
    def test_linear_interpolation_is_exact_at_nodes_and_linear_between(self):
        shape, stride = (9, 10, 12), 2
        positions = node_grid(shape, stride, 'cpu')
        vectors = torch.randn(1, positions.shape[1], 3)
        control, step = nodes_to_ctrlgrid(vectors, positions, shape, stride)
        field = dense_field_from_ctrlgrid_linear(control, shape, step)
        self.assertEqual(tuple(field.shape), (1, 3, *shape))
        torch.testing.assert_close(field[:, :, ::stride, ::stride, ::stride], control)
        torch.testing.assert_close(field[:, :, 1, 0, 0], (control[:, :, 0, 0, 0] + control[:, :, 1, 0, 0]) / 2)
        torch.testing.assert_close(field[:, :, 0, 9, 0], control[:, :, 0, 4, 0])       # past the last node: replicated
        ramp = positions[..., :1].expand(-1, -1, 3).contiguous()                          # a linear field is reproduced
        control, step = nodes_to_ctrlgrid(ramp, positions, shape, stride)
        linear = dense_field_from_ctrlgrid_linear(control, shape, step)
        torch.testing.assert_close(linear[0, 0, :, 0, 0], torch.arange(9.))
        # The B-spline does not interpolate the nodes; the linear field does.
        spline = dense_field_from_ctrlgrid_bspline(nodes_to_ctrlgrid(vectors, positions, shape, stride)[0], shape, step)
        self.assertFalse(torch.allclose(spline[:, :, ::stride, ::stride, ::stride], nodes_to_ctrlgrid(vectors, positions, shape, stride)[0], atol=1e-3))

    def test_inverse_displacement(self):
        shape = (20, 22, 24)
        grid = torch.stack(torch.meshgrid(*[torch.arange(n, dtype=torch.float32) for n in shape], indexing='ij'))
        field = torch.stack([1.5 * torch.sin(grid[1] / 6), 1.2 * torch.cos(grid[2] / 7), 0.8 * torch.sin(grid[0] / 5)])[None]
        inverse = invert_displacement(field)
        interior = (slice(None), slice(None), slice(4, -4), slice(4, -4), slice(4, -4))
        self.assertLess(compose_displacements(inverse, field)[interior].abs().max().item(), 2e-2)
        self.assertLess(compose_displacements(field, inverse)[interior].abs().max().item(), 2e-2)


class StageTests(unittest.TestCase):
    def run_model(self, **options):
        fixed, moving, mask = volume()
        config = ModelConfig(model='votemorph_coarsetofinest_svf', **{**SMALL, **options})
        model = make_model(config).train()
        output = model(fixed, moving, fixed_mask=mask, moving_mask=mask, compute_capacity=True)
        criterion = RegistrationLoss(LossConfig(lncc_window=3, lam_dice=1.0, dice_loss='hybrid'), 3, config).train()
        labels = (torch.rand(1, 1, 16, 16, 16) * 3).long()
        batch = dict(fixed=fixed, moving=moving, fixed_mask=mask, moving_mask=mask, fixed_labels=labels, moving_labels=labels)
        terms = criterion(output, batch)
        terms['total'].backward()
        self.assertTrue(torch.isfinite(terms['total']))
        return config, model, output, criterion, terms

    def test_base_has_three_stages_and_auxiliary_similarity(self):
        config, model, output, criterion, terms = self.run_model()
        self.assertEqual(output['stage_names'], ['coarse', 'fine', 'finer'])
        self.assertNotEqual(float(terms['aux_sim']), 0.0)
        self.assertEqual(float(output['U_dense'].abs().max() < 1e-2), 1.0)    # the head starts near identity

    def test_stride_one_stage(self):
        config, model, output, criterion, terms = self.run_model(finest_stage=True, finest_k=4)
        self.assertEqual(output['stage_names'], ['coarse', 'fine', 'finer', 'finest'])
        self.assertEqual(len(output['regularization_fields']), 4)
        self.assertEqual(tuple(output['finest_velocity'].shape), (1, 3, 16, 16, 16))
        self.assertEqual(criterion.stage_names[-1], 'finest')
        with self.assertRaises(ValueError):
            ModelConfig(model='votemorph_svf', finest_stage=True)

    def test_refinement_head(self):
        config, model, output, criterion, terms = self.run_model(refine_head='cnn', refine_ch=4)
        self.assertEqual(output['stage_names'], ['coarse', 'fine', 'finer', 'refine'])
        self.assertEqual(len(output['stage_displacements']), 4)
        self.assertIsNotNone(model.refine.output.weight.grad)
        self.assertGreater(float(model.refine.output.weight.grad.abs().sum()), 0)
        displacement = make_model(ModelConfig(model='votemorph_disp', refine_head='cnn', refine_ch=4, **SMALL)).eval()
        fixed, moving, mask = volume()
        self.assertEqual(displacement(fixed, moving, fixed_mask=mask, moving_mask=mask)['stage_names'], ['fine', 'refine'])

    def test_refinement_rounds(self):
        single = make_model(ModelConfig(model='votemorph_coarsetofinest_svf', refine_head='cnn', refine_ch=4, **SMALL))
        for share, extra_heads in ((True, 0), (False, 1)):
            config, model, output, criterion, terms = self.run_model(refine_head='cnn', refine_ch=4, refine_rounds=2, refine_share=share)
            self.assertEqual(output['stage_names'], ['coarse', 'fine', 'finer', 'refine', 'refine2'])
            self.assertEqual(len(output['stage_displacements']), 5)
            self.assertEqual(len(output['regularization_fields']), 5)
            self.assertEqual(tuple(output['refine2_velocity'].shape), (1, 3, 16, 16, 16))
            self.assertEqual(len(model.refine_extra), extra_heads)
            head = model.refine_extra[0] if extra_heads else model.refine
            self.assertGreater(float(head.output.weight.grad.abs().sum()), 0)
            parameters = lambda module: sum(value.numel() for value in module.parameters())
            self.assertEqual(parameters(model) - parameters(single), extra_heads * parameters(single.refine))
            self.assertEqual(criterion.stage_names[-1], 'refine2')
        # One round is the model as it was: same modules and parameter names, so existing checkpoints load unchanged.
        self.assertEqual(len(single.refine_extra), 0)
        self.assertFalse(any('refine_extra' in name for name in single.state_dict()))
        loss = RegistrationLoss(LossConfig(lncc_window=3, lam_dice=1.0, dice_loss='final', stage_reg_weights='1,1,1,2,0.5', dice_w_refine=.7), 3,
                                ModelConfig(model='votemorph_coarsetofinest_svf', refine_head='cnn', refine_ch=4, refine_rounds=2, **SMALL))
        self.assertEqual(loss.stage_multipliers[-2:], [.5, .5])
        self.assertEqual(loss.dice_stages(), [(4, .7)])
        with self.assertRaises(ValueError):
            ModelConfig(model='votemorph_coarsetofinest_svf', refine_rounds=2)

    def test_multi_window_lncc(self):
        from model.losses import LNCC, MultiWindowLNCC
        fixed, moving, mask = volume()
        self.assertEqual(LossConfig(lncc_window=7).similarity_windows(), (7,))
        self.assertEqual(LossConfig(lncc_windows='9,5').similarity_windows(), (9, 5))
        config = ModelConfig(model='votemorph_coarsetofinest_svf', **SMALL)
        self.assertIsInstance(RegistrationLoss(LossConfig(lncc_window=3, lam_dice=0), 3, config).lncc, LNCC)
        criterion = RegistrationLoss(LossConfig(lncc_windows='5,3', lam_dice=0), 3, config)
        self.assertIsInstance(criterion.lncc, MultiWindowLNCC)
        expected = (LNCC(5)(moving, fixed, mask) + LNCC(3)(moving, fixed, mask)) / 2
        self.assertAlmostEqual(float(criterion.lncc(moving, fixed, mask)), float(expected), places=6)
        model = make_model(config).train()
        terms = criterion(model(fixed, moving, fixed_mask=mask, moving_mask=mask, compute_capacity=True),
                          dict(fixed=fixed, moving=moving, fixed_mask=mask, moving_mask=mask))
        terms['total'].backward()
        self.assertTrue(torch.isfinite(terms['total']))
        for invalid in ('4,5', '5,5', 'a,3'):
            with self.assertRaises(ValueError):
                LossConfig(lncc_windows=invalid)

    def test_symmetric_similarity(self):
        fixed, moving, mask = volume()
        batch = dict(fixed=fixed, moving=moving, fixed_mask=mask, moving_mask=mask)
        for options in ({}, {'refine_head': 'cnn', 'refine_ch': 4, 'refine_rounds': 2}):
            config = ModelConfig(model='votemorph_coarsetofinest_svf', **{**SMALL, **options})
            torch.manual_seed(3)
            model = make_model(config).train()
            output = model(fixed, moving, fixed_mask=mask, moving_mask=mask, compute_capacity=True)
            plain = RegistrationLoss(LossConfig(lncc_window=3, lam_dice=0), 3, config)(output, batch)
            self.assertEqual(float(plain['sym']), 0.0)                       # off by default: the total is unchanged
            criterion = RegistrationLoss(LossConfig(lncc_window=3, lam_dice=0, lam_sym=1.0), 3, config)
            terms = criterion(output, batch)
            inverse = model.inverse_displacement(output)                      # the loss inverts the map the same way
            from model.utils import warp_moving_with_dense_field
            expected = criterion._similarity(warp_moving_with_dense_field(fixed, inverse), moving, mask)
            self.assertAlmostEqual(float(terms['sym']), float(expected), places=5)
            self.assertAlmostEqual(float(terms['total']), float(plain['total'] + terms['sym']), places=5)
            terms['total'].backward()
            self.assertTrue(torch.isfinite(terms['total']))
        with self.assertRaises(ValueError):                                   # a displacement model has no exact inverse
            RegistrationLoss(LossConfig(lam_dice=0, lam_sym=1.0), 3, ModelConfig(model='votemorph_coarsetofinest_disp', **SMALL))

    def test_new_switches_keep_run_names(self):
        from dataclasses import asdict
        from configuration_data import NAME_NEUTRAL_DEFAULTS
        for config in (ModelConfig(model='votemorph_coarsetofinest_svf'), LossConfig()):
            for name in ('refine_rounds', 'refine_share', 'lncc_windows', 'lam_sym'):
                if name in asdict(config):
                    self.assertEqual(asdict(config)[name], NAME_NEUTRAL_DEFAULTS[name])

    def test_inverse_of_a_prediction(self):
        for name, options, tolerance in (('votemorph_coarsetofinest_svf', {}, 5e-2), ('votemorph_coarsetofinest_svf', {'refine_head': 'cnn', 'refine_ch': 4}, 5e-2),
                                         ('votemorph_svf', {}, 5e-2)):
            fixed, moving, mask = volume()
            torch.manual_seed(5)
            model = make_model(ModelConfig(model=name, **{**SMALL, **options, 'svf_steps': 7})).eval()
            torch.nn.init.normal_(model.head.mlp[-1].weight, std=.3)                   # a visible, smooth deformation
            with torch.inference_mode():
                output = model(fixed, moving, fixed_mask=mask, moving_mask=mask)
                inverse = model.inverse_displacement(output)
            interior = (slice(None), slice(None), slice(3, -3), slice(3, -3), slice(3, -3))
            self.assertGreater(float(output['U_dense'].abs().max()), .05)
            residual = compose_displacements(inverse, output['U_dense'])[interior].abs().max().item()
            self.assertLess(residual, tolerance, name)
        displacement = make_model(ModelConfig(model='votemorph_disp', **SMALL)).eval()
        with torch.inference_mode(), self.assertRaisesRegex(ValueError, 'SVF model'):
            displacement.inverse_displacement(displacement(fixed, moving, fixed_mask=mask, moving_mask=mask))

    def test_linear_finer_stage_and_two_rounds_and_wide(self):
        self.run_model(finer_interpolator='linear')
        config, model, output, criterion, terms = self.run_model(match_rounds=2)
        self.assertEqual(len(model.round_modules['shared']), 1)
        self.run_model(feat_ch=16, heads=4, head_hidden=32, match_rounds=2, match_uncertainty=True, intra_gnn='gated')

    def test_stage_weights_cover_the_extra_stages(self):
        self.assertEqual(LossConfig(stage_reg_weights='3,1,0.3').stage_weights(),
                         dict(coarse=3., fine=1., finer=.3, finest=1., refine=1., coarsest=3.))
        self.assertEqual(LossConfig(stage_reg_weights='1,1,1,2,0.5').stage_weights()['refine'], .5)
        for bad in ('1,1', '1,1,1,1,1,1', '0,0,0', 'a,b,c'):
            with self.assertRaises(ValueError):
                LossConfig(stage_reg_weights=bad)
        one_stage = RegistrationLoss(LossConfig(lncc_window=3, lam_dice=0), 3, 'votemorph_svf')   # auxiliary term is simply inactive
        self.assertEqual(one_stage.stage_names, ['fine'])


class CompatibilityTests(unittest.TestCase):
    def test_legacy_checkpoint_configuration(self):
        saved = {k: v for k, v in ModelConfig(model='votemorph_svf', position_bias='linear').to_dict().items() if k not in LEGACY_MODEL_FIELDS}
        restored = ModelConfig(**{**LEGACY_MODEL_FIELDS, **saved})
        self.assertEqual((restored.head_offsets, restored.match_rounds, restored.refine_head, restored.finest_stage, restored.position_bias),
                         ('mean', 1, 'none', False, 'linear'))
        self.assertEqual(ModelConfig().head_offsets, 'per_head')
        self.assertTrue(set(LEGACY_MODEL_FIELDS) <= set(ModelConfig.__dataclass_fields__))
        self.assertTrue(set(COMPUTE_ONLY_FIELDS) <= set(ModelConfig.__dataclass_fields__) | set(LossConfig.__dataclass_fields__))

    def test_chunk_size_does_not_change_the_field(self):
        fixed, moving, mask = volume()
        torch.manual_seed(3)
        first = make_model(ModelConfig(model='votemorph_coarsetofinest_svf', **{**SMALL, 'query_chunk': 5})).eval()
        second = make_model(ModelConfig(model='votemorph_coarsetofinest_svf', **{**SMALL, 'query_chunk': 100000})).eval()
        second.load_state_dict(first.state_dict())
        torch.nn.init.normal_(first.head.mlp[-1].weight, std=.05); second.load_state_dict(first.state_dict())
        with torch.inference_mode():
            a = first(fixed, moving, fixed_mask=mask, moving_mask=mask)['U_dense']
            b = second(fixed, moving, fixed_mask=mask, moving_mask=mask)['U_dense']
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        self.assertGreater(float(a.abs().max()), 1e-3)

    def test_label_mapping_matches_the_reference_loop(self):
        from data import trans
        from registration_data import InputTransforms
        table = [0, 2, 3, 41, 42, 1002, 77]
        rng = np.random.default_rng(0)
        for dtype in (np.int16, np.uint8, np.float32, np.float64):
            usable = [value for value in table if value <= np.iinfo(np.uint8).max] if dtype == np.uint8 else table
            labels = rng.choice(usable, size=(1, 6, 7, 8)).astype(dtype)
            image = rng.random((1, 6, 7, 8)).astype(np.float32)
            reference = trans.Seg_norm(); reference.seg_table = np.asarray(table)
            expected = reference([image, labels])[1].astype(np.int16)
            image_out, labels_out = InputTransforms(table)([image, labels])
            self.assertEqual(labels_out.dtype, np.int16); self.assertEqual(image_out.dtype, np.float32)
            np.testing.assert_array_equal(labels_out, expected)
        with self.assertRaisesRegex(ValueError, 'missing from the configured label table'):
            InputTransforms(table)([image, np.full((1, 6, 7, 8), 5, np.int16)])
        with self.assertRaisesRegex(ValueError, 'must be integers'):
            InputTransforms(table)([image, np.full((1, 6, 7, 8), 2.5, np.float32)])


class AugmentationTests(unittest.TestCase):
    def test_spatial_part_is_shared_and_types_are_kept(self):
        from augmentation import augment_batch
        torch.manual_seed(4)
        shape = (12, 14, 16)
        labels = (torch.rand(1, 1, *shape) * 4).long()
        mask = torch.zeros(1, 1, *shape, dtype=torch.bool); mask[..., 2:-2, 2:-2, 2:-2] = True
        image = torch.rand(1, 1, *shape) * mask
        batch = dict(fixed=image, moving=image.clone(), fixed_mask=mask, moving_mask=mask.clone(),
                     fixed_labels=labels, moving_labels=labels.clone(), affine=torch.eye(4)[None], index=torch.tensor([0]))
        result = augment_batch(batch)
        self.assertTrue(torch.equal(result['fixed_labels'], result['moving_labels']))     # same flips and affine for both
        self.assertTrue(torch.equal(result['fixed_mask'], result['moving_mask']))
        self.assertEqual((result['fixed_labels'].dtype, result['fixed_mask'].dtype, result['fixed'].dtype), (torch.int64, torch.bool, torch.float32))
        self.assertTrue(set(result['fixed_labels'].unique().tolist()) <= {0, 1, 2, 3})
        self.assertFalse(torch.equal(result['fixed'], result['moving']))                  # intensity is drawn per image
        for role in ('fixed', 'moving'):
            self.assertTrue((result[role][~result[role + '_mask']] == 0).all())           # background stays zero
            self.assertTrue(torch.isfinite(result[role]).all())
        self.assertTrue(torch.equal(result['affine'], batch['affine']))
        self.assertTrue(torch.equal(batch['fixed'], image))                               # the input batch is not modified
        self.assertFalse(torch.equal(result['fixed_labels'], labels))

    def test_cli_flags(self):
        from votemorph_cli import inference_parser, training_parser
        self.assertFalse(training_parser().parse_args([]).augment)
        self.assertTrue(training_parser().parse_args(['--augment', '--augment-strength', '0.5']).augment)
        self.assertFalse(inference_parser().parse_args(['--checkpoint', 'best.pt']).symmetric)
        self.assertTrue(inference_parser().parse_args(['--checkpoint', 'best.pt', '--symmetric']).symmetric)


if __name__ == '__main__':
    unittest.main()
