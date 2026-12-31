from pathlib import Path
import tempfile
import unittest

from votemorph_cli import inference_parser, training_parser
from pair_selection import check_pair_files, evaluation_directories, validation_directories
from smoke_test import _folders, _test_folders


class PairDirectoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.args = inference_parser().parse_args(['--checkpoint', 'best.pt', '--root-dir', str(self.root)])
        self.pairs = [{'fixed': 'fixed.nii.gz', 'moving': 'moving.nii.gz'}]

    def files(self, suffix, include_labels=True):
        prefixes = ('images', 'masks', 'labels') if include_labels else ('images', 'masks')
        for prefix in prefixes:
            folder = self.root / (prefix + suffix)
            folder.mkdir(exist_ok=True)
            for name in self.pairs[0].values():
                (folder / name).write_text(suffix)

    def test_default_folders_are_independent_and_do_not_mutate_training(self):
        validation = validation_directories(self.args)
        testing = evaluation_directories(self.args, self.pairs)
        for args, suffix in ((self.args, 'Tr'), (validation, 'Val'), (testing, 'Ts')):
            self.assertEqual((args.images_dir, args.masks_dir, args.labels_dir),
                             ('images' + suffix, 'masks' + suffix, 'labels' + suffix))

    def test_missing_split_files_do_not_fall_back_to_training(self):
        self.files('Tr')
        check_pair_files(self.args, self.pairs, 'Training')
        for settings, suffix in ((validation_directories(self.args), 'Val'),
                                 (evaluation_directories(self.args, self.pairs), 'Ts')):
            with self.subTest(suffix=suffix), self.assertRaisesRegex(FileNotFoundError, 'images' + suffix):
                check_pair_files(settings, self.pairs, suffix)
            self.files(suffix)
            check_pair_files(settings, self.pairs, suffix)
            self.assertEqual((self.root / settings.images_dir / 'fixed.nii.gz').read_text(), suffix)

    def test_explicit_relative_absolute_and_partial_overrides(self):
        absolute = str(self.root / 'external_masks')
        self.args.val_images_dir = 'validation/images'
        self.args.val_masks_dir = absolute
        self.args.test_labels_dir = 'testing/segmentations'
        validation = validation_directories(self.args)
        testing = evaluation_directories(self.args, self.pairs)
        self.assertEqual(validation.images_dir, 'validation/images')
        self.assertEqual(self.root / validation.masks_dir, Path(absolute))
        self.assertEqual(validation.labels_dir, 'labelsVal')
        self.assertEqual(testing.images_dir, 'imagesTs')
        self.assertEqual(testing.labels_dir, 'testing/segmentations')

    def test_shared_folders_require_explicit_selection(self):
        self.files('Tr')
        for prefix in ('images', 'masks', 'labels'):
            setattr(self.args, 'val_' + prefix + '_dir', prefix + 'Tr')
            setattr(self.args, 'test_' + prefix + '_dir', prefix + 'Tr')
        check_pair_files(validation_directories(self.args), self.pairs, 'Validation')
        check_pair_files(evaluation_directories(self.args, self.pairs), self.pairs, 'Test')

    def test_smoke_folder_arguments_survive_training_and_inference_parsers(self):
        self.args.val_images_dir = 'custom_validation_images'
        self.args.val_masks_dir = 'custom_validation_masks'
        self.args.val_labels_dir = 'custom_validation_labels'
        self.args.test_images_dir = 'custom_test_images'
        self.args.test_masks_dir = 'custom_test_masks'
        self.args.test_labels_dir = 'custom_test_labels'
        train = training_parser().parse_args(_folders(self.args))
        infer = inference_parser().parse_args(['--checkpoint', 'best.pt'] + _folders(self.args) + _test_folders(self.args))
        for name in ('images_dir', 'masks_dir', 'labels_dir', 'val_images_dir', 'val_masks_dir', 'val_labels_dir'):
            self.assertEqual(getattr(train, name), getattr(self.args, name))
            self.assertEqual(getattr(infer, name), getattr(self.args, name))
        testing = evaluation_directories(infer, self.pairs)
        self.assertEqual(testing.images_dir, 'custom_test_images')
        self.assertEqual(testing.masks_dir, 'custom_test_masks')
        self.assertEqual(testing.labels_dir, 'custom_test_labels')

    def test_unlabeled_test_still_uses_test_images_and_masks(self):
        self.files('Ts', include_labels=False)
        args = evaluation_directories(self.args, self.pairs)
        check_pair_files(args, self.pairs, 'Test', require_labels=False)
        with self.assertRaisesRegex(FileNotFoundError, 'labelsTs'):
            check_pair_files(args, self.pairs, 'Test', require_labels=True)


if __name__ == '__main__':
    unittest.main()
