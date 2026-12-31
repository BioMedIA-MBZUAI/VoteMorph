import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


RUNTIME_AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ('torch', 'nibabel', 'skimage', 'matplotlib'))


@unittest.skipUnless(RUNTIME_AVAILABLE, 'PyTorch and NIfTI pipeline dependencies are required')
class PipelineTests(unittest.TestCase):
    def test_custom_labels_and_disabled_rigid_survive_reload(self):
        from unittest.mock import patch
        import nibabel as nib
        import numpy as np
        from synthetic_data import make_synthetic_dataset
        from train_votemorph import main as train
        from infer_votemorph import main as infer
        from registration_common import read_checkpoint
        with tempfile.TemporaryDirectory() as temporary, patch('registration_data.ants_module', side_effect=AssertionError('Rigid path was called')):
            root = Path(temporary)
            data = make_synthetic_dataset(root / 'data', shape=(12, 14, 12))
            for path in data.glob('labels*/*.nii.gz'):
                source = nib.load(path)
                labels = np.asarray(source.dataobj).copy()
                labels[labels == 1] = 10
                labels[labels == 2] = 50
                nib.save(nib.Nifti1Image(labels, source.affine, source.header), path)
            table = root / 'labels.json'
            table.write_text('[0, 10, 50]')
            for prefix in ('images', 'masks', 'labels'):
                (data / (prefix + 'Val')).rename(data / ('custom_' + prefix + 'Val'))
            checkpoint = train(['--root-dir', str(data), '--prealign', 'none', '--device', 'cpu', '--threads', '1',
                                '--val-images-dir', 'custom_imagesVal', '--val-masks-dir', 'custom_masksVal',
                                '--val-labels-dir', 'custom_labelsVal',
                                '--label-ids-json', str(table), '--train-limit', '1', '--val-limit', '1', '--epochs', '1',
                                '--feat-ch', '8', '--base-ch', '4', '--depth', '2', '--heads', '2', '--fine-k', '4',
                                '--sim-loss', 'mse', '--output-dir', str(root / 'training')])
            self.assertEqual(read_checkpoint(checkpoint)['config']['preprocessing']['label_ids'], [0, 10, 50])
            self.assertEqual(read_checkpoint(checkpoint)['config']['data']['val_images_dir'], 'custom_imagesVal')
            table.unlink()
            output = infer(['--checkpoint', str(checkpoint), '--device', 'cpu', '--threads', '1', '--limit', '1',
                            '--output-dir', str(root / 'inference')])
            summary = __import__('result_schema').read_summary(output)
            self.assertEqual(json.loads((output / 'run_config.json').read_text())['data_locations']['images_dir'], 'custom_imagesVal')
            self.assertIn('dice_label_50_mean', summary)
            labels = nib.load(output / 'pair_00000/moving_to_fixed/warped_labels_original_ids.nii.gz').get_fdata()
            self.assertTrue(set(np.unique(labels)).issubset({0, 10, 50}))

    def test_all_six_smokes_and_unlabeled_inference(self):
        from smoke_test import main as smoke
        from infer_votemorph import main as infer
        with tempfile.TemporaryDirectory() as temporary:
            run = smoke(['--model', 'all', '--device', 'cpu', '--threads', '1', '--precision', 'float32',
                         '--synthetic', '--prealign', 'none', '--output-dir', temporary])
            results = json.loads((run / 'smoke_results.json').read_text())
            self.assertEqual(len(results), 6)
            self.assertTrue(all(item['status'] == 'passed' for item in results))
            checkpoint = next(item['checkpoint'] for item in results if item['model'] == 'votemorph_svf')
            output = infer(['--checkpoint', checkpoint, '--device', 'cpu', '--threads', '1',
                            '--root-dir', str(run / 'synthetic_dataset'), '--split', 'test', '--limit', '2',
                            '--without-labels', '--test-labels-dir', 'absent_labels', '--output-dir', str(run / 'unlabeled')])
            summary = __import__('result_schema').read_summary(output)
            self.assertIsNone(summary['dice_mean'])
            self.assertEqual(summary['dice_count'], 0)
            self.assertEqual(summary['pairs'], 2)

    def test_enhanced_pipeline_and_checkpoint(self):
        from smoke_test import main as smoke
        import torch
        with tempfile.TemporaryDirectory() as temporary:
            run = smoke(['--model', 'votemorph_coarsetofinest_disp', '--synthetic', '--device', 'cpu',
                         '--threads', '1', '--feature-mode', 'pyramid', '--intra-gnn', 'gated', '--share-gnn',
                         '--position-bias', 'mlp', '--normalize-position', '--mask-attention', '--match-uncertainty',
                         '--separate-heads', '--separate-attention', '--lam-aux-sim', '.1', '--lam-inverse', '.01',
                         '--lam-cell-jac', '.01', '--cell-metrics', '--train-metrics', '--output-dir', temporary])
            result = json.loads((run / 'smoke_results.json').read_text())[0]
            self.assertTrue(result['checkpoint'].endswith('best.pt'))
            import csv
            with (Path(result['checkpoint']).parent / 'history.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(rows and all(0 <= float(row['validation_cell_fold_fraction']) <= 1 for row in rows))
            checkpoint = torch.load(result['checkpoint'], map_location='cpu', weights_only=True)
            self.assertEqual(checkpoint['config']['model']['intra_gnn'], 'gated')
            self.assertEqual(checkpoint['format_version'], 3)

    def test_checkpoint_resume_matches_two_uninterrupted_epochs(self):
        import torch
        from synthetic_data import make_synthetic_dataset
        from train_votemorph import main as train
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = make_synthetic_dataset(root / 'data', shape=(12, 14, 12))
            runtime = ['--root-dir', str(data), '--device', 'cpu', '--threads', '1', '--precision', 'float32']
            settings = ['--model', 'votemorph_disp', '--prealign', 'none', '--sim-loss', 'mse', '--lam-dice', '0',
                        '--feat-ch', '8', '--base-ch', '4', '--depth', '2', '--heads', '2', '--fine-k', '4', '--query-chunk', '32']
            train(runtime + settings + ['--epochs', '1', '--output-dir', str(root / 'resumed')])
            train(runtime + ['--resume', str(root / 'resumed/last.pt'), '--epochs', '2', '--no-feature-checkpoint', '--dice-chunk', '1'])
            train(runtime + settings + ['--epochs', '2', '--output-dir', str(root / 'continuous')])
            resumed = torch.load(root / 'resumed/last.pt', map_location='cpu', weights_only=True)
            continuous = torch.load(root / 'continuous/last.pt', map_location='cpu', weights_only=True)
            self.assertEqual(resumed['epoch'], 2)
            self.assertFalse(resumed['config']['model']['feature_checkpoint'])
            self.assertEqual(resumed['config']['loss']['dice_chunk'], 1)
            for key in resumed['state_dict']:
                torch.testing.assert_close(resumed['state_dict'][key], continuous['state_dict'][key], atol=1e-6, rtol=1e-5)


@unittest.skipUnless(RUNTIME_AVAILABLE and importlib.util.find_spec('ants') is not None, 'ANTsPy and the pipeline dependencies are required')
class AntsGeometryTests(unittest.TestCase):
    def test_ants_field_axes_and_affine_composition(self):
        import ants
        import nibabel as nib
        import numpy as np
        from registration_data import as_ants
        shape = (18, 20, 22)
        grid = np.indices(shape, dtype=np.float32)
        image = grid[0] + 3 * grid[1] + 7 * grid[2]
        angle = .2
        basis = np.array([[np.cos(angle), -np.sin(angle), 0],
                          [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]) @ np.diag([1.25, 1.5, 2])
        affine = np.eye(4)
        affine[:3, :3], affine[:3, 3] = basis, [12, -8, 3]
        reference = nib.Nifti1Image(image, affine)
        fixed = as_ants(image, reference)
        lps_basis = np.diag([-1, -1, 1]) @ basis
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            for axis in range(3):
                flow = np.zeros((*shape, 3), dtype=np.float32)
                flow[..., :] = lps_basis[:, axis]
                path = work / 'warp.nii.gz'
                ants.image_write(as_ants(flow, reference), str(path))
                actual = ants.apply_transforms(fixed, fixed, [str(path)], whichtoinvert=[False]).numpy()
                np.testing.assert_allclose(actual[3:-3, 3:-3, 3:-3],
                                           (image + (1, 3, 7)[axis])[3:-3, 3:-3, 3:-3], atol=2e-4)
            matrix = np.diag([1.05, 1, 1])
            transform = ants.create_ants_transform(transform_type='AffineTransform', dimension=3,
                                                   matrix=matrix, translation=(.25, 0, 0), center=(0, 0, 0))
            affine_path = work / 'affine.mat'
            ants.write_transform(transform, str(affine_path))
            flow = np.zeros((*shape, 3), dtype=np.float32)
            flow[:] = lps_basis[:, 0]
            warp_path = work / 'warp.nii.gz'
            ants.image_write(as_ants(flow, reference), str(warp_path))
            affine_warped = ants.apply_transforms(fixed, fixed, [str(affine_path)], whichtoinvert=[False])
            sequential = ants.apply_transforms(fixed, affine_warped, [str(warp_path)], whichtoinvert=[False]).numpy()
            composed = ants.apply_transforms(fixed, fixed, [str(warp_path), str(affine_path)], whichtoinvert=[False, False]).numpy()
            np.testing.assert_allclose(composed[4:-4, 4:-4, 4:-4], sequential[4:-4, 4:-4, 4:-4], atol=3e-4)


if __name__ == '__main__':
    unittest.main()
