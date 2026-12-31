import json
from pathlib import Path, PurePosixPath
import random
import tempfile
from types import SimpleNamespace
import unittest

from create_registration_pairs import create_registration_pairs
from pair_selection import select_pairs


class PairGenerationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'dataset.json'
        self.names = [f'subject_{index:03d}.nii.gz' for index in range(1, 11)]
        self.write_names(self.names)

    def write_names(self, names):
        self.source.write_text(json.dumps({'training': [{'image': './imagesTr/' + name,
                                                        'label': './labelsTr/' + name, 'mask': './masksTr/' + name} for name in names]}))

    def test_adjacent_order_files_and_input_preservation(self):
        original = self.source.read_bytes()
        result = create_registration_pairs(self.source, self.root / 'pairs', train_ratio=.6)
        self.assertEqual(result['subjects'], {'train': self.names[:6], 'val': self.names[6:]})
        self.assertEqual(result['registration_train'], [{'fixed': a, 'moving': b} for a, b in zip(self.names[:5], self.names[1:6])])
        self.assertEqual(result['registration_val'], [{'fixed': a, 'moving': b} for a, b in zip(self.names[6:9], self.names[7:])])
        combined = json.loads(Path(result['files']['combined']).read_text())
        self.assertEqual(set(combined), {'registration_train', 'registration_val'})
        for split in ('train', 'val'):
            key = 'registration_' + split
            self.assertEqual(json.loads(Path(result['files'][split]).read_text()), {key: combined[key]})
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(len(list((self.root / 'pairs').iterdir())), 3)

    def test_random_exact_count_unique_pairs_and_no_leakage(self):
        result = create_registration_pairs(self.source, self.root / 'random', .6, mode='random', pairs_num=10)
        self.assertEqual(len(result['registration_train']), 6)
        self.assertEqual(len(result['registration_val']), 4)
        for split in ('train', 'val'):
            pairs = result['registration_' + split]
            allowed = set(result['subjects'][split])
            self.assertEqual(len(pairs), len({(p['fixed'], p['moving']) for p in pairs}))
            self.assertTrue(all(p['fixed'] != p['moving'] and set(p.values()) <= allowed for p in pairs))
        self.assertFalse(set(result['subjects']['train']) & set(result['subjects']['val']))

    def test_seed_reproducibility_shuffle_and_no_global_random_side_effect(self):
        random.seed(17)
        state = random.getstate()
        kwargs = dict(train_ratio=.6, mode='random', pairs_num=10, seed=31, shuffle_subjects=True)
        first = create_registration_pairs(self.source, self.root / 'first', **kwargs)
        second = create_registration_pairs(self.source, self.root / 'second', **kwargs)
        third = create_registration_pairs(self.source, self.root / 'third', **{**kwargs, 'seed': 32})
        for key in ('subjects', 'registration_train', 'registration_val'):
            self.assertEqual(first[key], second[key])
        self.assertNotEqual(first['subjects'], third['subjects'])
        self.assertEqual(random.getstate(), state)

    def test_all_ordered_pairs_at_capacity(self):
        self.write_names(self.names[:4])
        result = create_registration_pairs(self.source, self.root / 'all', .5, 'random', 4)
        for split in ('train', 'val'):
            first, second = result['subjects'][split]
            actual = {(p['fixed'], p['moving']) for p in result['registration_' + split]}
            self.assertEqual(actual, {(first, second), (second, first)})

    def test_invalid_splits_and_counts_write_no_outputs(self):
        invalid = [{'train_ratio': value} for value in (0, 1, float('nan'), float('inf'), True)]
        invalid += [{'mode': 'random', 'pairs_num': value} for value in (None, 1, True, 3.5, 1000)]
        invalid += [{'mode': 'adjacent', 'pairs_num': 10}, {'mode': 'bad'}, {'seed': -1}, {'train_ratio': .95}]
        for index, settings in enumerate(invalid):
            output = self.root / f'invalid_{index}'
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                create_registration_pairs(self.source, output, **settings)
            self.assertFalse(output.exists())

    def test_duplicate_basenames_and_malformed_training(self):
        values = [None, {}, {'training': []}, {'training': [None]}, {'training': [{'image': ''}]}]
        values += [{'training': [{'image': './a/shared.nii.gz'}, {'image': './b/shared.nii.gz'}]}]
        for description in values:
            self.source.write_text(json.dumps(description))
            with self.subTest(description=description), self.assertRaises(ValueError):
                create_registration_pairs(self.source, self.root / 'invalid')

    def test_explicit_overwrite_and_input_collision(self):
        result = create_registration_pairs(self.source, self.root / 'pairs', .6)
        before = {key: Path(path).read_bytes() for key, path in result['files'].items()}
        with self.assertRaises(FileExistsError):
            create_registration_pairs(self.source, self.root / 'pairs', .5)
        self.assertEqual(before, {key: Path(path).read_bytes() for key, path in result['files'].items()})
        replaced = create_registration_pairs(self.source, self.root / 'pairs', .5, overwrite=True)
        self.assertEqual(len(replaced['registration_train']), 4)
        collision = self.root / 'registration_pairs.json'
        collision.write_bytes(self.source.read_bytes())
        with self.assertRaises(ValueError):
            create_registration_pairs(collision, self.root, .5, overwrite=True)
        self.assertEqual(collision.read_bytes(), self.source.read_bytes())

    def test_existing_loader_accepts_combined_keyed_and_legacy_lists(self):
        result = create_registration_pairs(self.source, self.root / 'pairs', .6)
        args = SimpleNamespace(root_dir=str(self.root), dataset_json=result['files']['combined'])
        for split in ('train', 'val'):
            expected = [{role: Path(value).name for role, value in pair.items()}
                        for pair in result['registration_' + split]]
            self.assertEqual(select_pairs(args, split), expected)
            self.assertEqual(select_pairs(args, split, result['files'][split]), expected)
            self.assertEqual(select_pairs(args, split, result['files']['combined']), expected)
            legacy = self.root / f'{split}_legacy.json'
            legacy.write_text(json.dumps(expected))
            self.assertEqual(select_pairs(args, split, str(legacy)), expected)
        with self.assertRaisesRegex(ValueError, 'Missing registration_val'):
            select_pairs(args, 'val', result['files']['train'])

    def test_basenames_in_both_modes_and_all_files(self):
        paths = ['./imagesTr/subject_001.nii.gz', '../other/images/subject_002.nii.gz',
                 '/absolute/image folder/subject_003.nii.gz', r'.\imagesTr\subject_004.nii.gz']
        self.source.write_text(json.dumps({'training': [{'image': path} for path in paths]}))
        names = [PurePosixPath(path.replace('\\', '/')).name for path in paths]
        for mode, count in [('adjacent', None), ('random', 4)]:
            with self.subTest(mode=mode):
                result = create_registration_pairs(self.source, self.root / mode, .5, mode, count)
                self.assertEqual(result['subjects'], {'train': names[:2], 'val': names[2:]})
                for kind, filename in result['files'].items():
                    actual = json.loads(Path(filename).read_text())
                    keys = ['registration_train', 'registration_val'] if kind == 'combined' else ['registration_' + kind]
                    for key in keys:
                        expected_paths = set(names[:2] if key == 'registration_train' else names[2:])
                        self.assertEqual({value for pair in actual[key] for value in pair.values()}, expected_paths)

    def test_decimal_ratio_boundary(self):
        self.write_names([f'subject_{index:03d}.nii.gz' for index in range(100)])
        result = create_registration_pairs(self.source, self.root / 'decimal', .58)
        self.assertEqual(len(result['subjects']['train']), 58)
        self.assertEqual(len(result['subjects']['val']), 42)


if __name__ == '__main__':
    unittest.main()
