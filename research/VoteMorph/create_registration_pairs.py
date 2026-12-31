import argparse
import json
import math
import os
import random
from decimal import Decimal
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory


PAIR_KEYS = {'train': 'registration_train', 'val': 'registration_val'}


def _subject_names(description):
    if not isinstance(description, dict) or not isinstance(description.get('training'), list):
        raise ValueError('Input JSON must contain a training list of objects with image paths')
    names = []
    seen = set()
    for index, entry in enumerate(description['training']):
        value = entry.get('image') if isinstance(entry, dict) else None
        if not isinstance(value, str) or not value.strip() or '\x00' in value:
            raise ValueError(f'training[{index}].image must be a nonempty path string')
        portable = value.replace('\\', '/')
        name = PurePosixPath(portable).name
        if not name or name in ('.', '..') or portable.endswith('/'):
            raise ValueError(f'training[{index}].image must name an image file')
        if name in seen:
            raise ValueError(f'Duplicate image basename: {name}; each subject must have a unique basename')
        seen.add(name)
        names.append(name)
    return names


def _train_count(total, ratio):
    return int(Decimal(total) * Decimal(str(ratio)))


def _adjacent_pairs(names):
    return [{'fixed': fixed, 'moving': moving} for fixed, moving in zip(names, names[1:])]


def _random_pairs(names, count, rng):
    size = len(names)
    codes = rng.sample(range(size * (size - 1)), count)
    result = []
    for code in codes:
        fixed, moving = divmod(code, size - 1)
        moving += moving >= fixed
        result.append({'fixed': names[fixed], 'moving': names[moving]})
    return result


def create_registration_pairs(
    input_json: str | Path,
    output_dir: str | Path,
    train_ratio: float = 0.8,
    mode: str = 'adjacent',
    pairs_num: int | None = None,
    seed: int = 42,
    shuffle_subjects: bool = False,
    overwrite: bool = False,
) -> dict:
    """Split unique image basenames, generate disjoint pair sets, and write three JSON files.

    Subjects are split first: floor(N * train_ratio) for training, the rest for
    validation. Original order is preserved unless shuffle_subjects is enabled.
    Adjacent mode creates n-1 pairs per split. In random mode pairs_num is the
    total count: floor(pairs_num * train_ratio) training pairs and the remainder
    validation pairs. Ordered pairs are unique and never pair a subject with
    itself. Both directions of a pair are allowed within the same split.

    Image paths are reduced to basenames; the selected split determines the
    image, mask and label folders used by VoteMorph. Duplicate basenames
    are rejected for compatibility with the dataset API.
    Label/mask paths are not inspected and the input JSON is never modified.
    The returned dictionary contains pairs, subject lists and output paths.
    """
    if isinstance(train_ratio, bool) or not isinstance(train_ratio, (int, float)) or not math.isfinite(train_ratio) or not 0 < train_ratio < 1:
        raise ValueError('train_ratio must be a finite number strictly between 0 and 1')
    if mode not in ('adjacent', 'random'):
        raise ValueError('mode must be adjacent or random')
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    if not isinstance(shuffle_subjects, bool) or not isinstance(overwrite, bool):
        raise ValueError('shuffle_subjects and overwrite must be booleans')
    if mode == 'random' and (isinstance(pairs_num, bool) or not isinstance(pairs_num, int) or pairs_num < 2):
        raise ValueError('Random mode requires an integer pairs_num of at least 2')
    if mode == 'adjacent' and pairs_num is not None:
        raise ValueError('pairs_num is only used in random mode; omit it for adjacent mode')
    source = Path(input_json).expanduser().resolve()
    description = json.loads(source.read_text(encoding='utf-8'))
    names = _subject_names(description)
    rng = random.Random(seed)
    if shuffle_subjects:
        rng.shuffle(names)
    boundary = _train_count(len(names), train_ratio)
    subjects = {'train': names[:boundary], 'val': names[boundary:]}
    if min(map(len, subjects.values())) < 2:
        raise ValueError(f'The split gives {len(subjects["train"])} training and {len(subjects["val"])} validation images; each needs at least 2. Adjust train_ratio or add images.')
    if mode == 'adjacent':
        generated = {split: _adjacent_pairs(values) for split, values in subjects.items()}
    else:
        train_pairs = _train_count(pairs_num, train_ratio)
        counts = {'train': train_pairs, 'val': pairs_num - train_pairs}
        for split, values in subjects.items():
            maximum = len(values) * (len(values) - 1)
            if not 1 <= counts[split] <= maximum:
                raise ValueError(f'{split} requests {counts[split]} pairs from {len(values)} images; choose a total pairs_num/ratio giving 1 to {maximum} unique ordered pairs in this split')
        generated = {split: _random_pairs(values, counts[split], rng) for split, values in subjects.items()}
    combined = {PAIR_KEYS[split]: values for split, values in generated.items()}
    directory = Path(output_dir).expanduser().resolve()
    paths = {'combined': directory / 'registration_pairs.json',
             'train': directory / 'registration_train.json', 'val': directory / 'registration_val.json'}
    if any(path.resolve() == source for path in paths.values()):
        raise ValueError('An output would overwrite the input JSON; choose another output directory')
    for path in paths.values():
        if path.exists() and (not overwrite or not path.is_file()):
            raise FileExistsError(f'Output already exists: {path}. Use overwrite=True or --overwrite to replace files')
    payloads = {'combined': combined, **{split: {PAIR_KEYS[split]: generated[split]} for split in subjects}}
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.pairs_', dir=directory) as temporary:
        staged = []
        for name, destination in paths.items():
            path = Path(temporary) / destination.name
            path.write_text(json.dumps(payloads[name], indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
            staged.append((path, destination))
        for path, destination in staged:
            os.replace(path, destination)
    return {**combined, 'subjects': subjects, 'files': {name: str(path) for name, path in paths.items()}}


def build_parser():
    parser = argparse.ArgumentParser(description='Create subject-disjoint adjacent or random registration train/validation pairs')
    parser.add_argument('--input-json', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--train-ratio', type=float, default=0.8)
    parser.add_argument('--mode', choices=('adjacent', 'random'), default='adjacent')
    parser.add_argument('--pairs-num', type=int, help='Total number of pairs across both splits; required in random mode')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--shuffle-subjects', action='store_true', help='Shuffle subjects before splitting; otherwise preserve JSON order')
    parser.add_argument('--overwrite', action='store_true')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = create_registration_pairs(**vars(args))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f'{"Split":<12}{"Images":>10}{"Pairs":>10}')
    for split in ('train', 'val'):
        print(f'{split:<12}{len(result["subjects"][split]):>10}{len(result[PAIR_KEYS[split]]):>10}')
    for name, path in result['files'].items():
        print(f'{name}: {path}')
    return result


if __name__ == '__main__':
    main()
