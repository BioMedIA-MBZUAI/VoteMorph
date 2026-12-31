import copy
import json
from pathlib import Path


ROOT_DIR = '.'


def clean_pairs(values):
    if not isinstance(values, list):
        raise ValueError('A pair manifest must contain a list')
    result = []
    seen = set()
    for item in values:
        if not isinstance(item, dict) or not all(isinstance(item.get(role), str) for role in ('fixed', 'moving')):
            raise ValueError('Every pair must contain fixed and moving filename strings')
        pair = {role: Path(item[role]).name for role in ('fixed', 'moving')}
        key = pair['fixed'], pair['moving']
        if not all(key) or key[0] == key[1]:
            raise ValueError(f'Invalid self or empty pair: {pair}')
        if key in seen:
            raise ValueError(f'Duplicate ordered pair: {pair}')
        seen.add(key)
        result.append(pair)
    if not result:
        raise ValueError('The selected split has no pairs')
    return result


def select_pairs(args, split, pairs_json=None, ratio=1.0, limit=None):
    if not 0 < ratio <= 1:
        raise ValueError('Pair ratio must be in (0,1]')
    if pairs_json:
        values = json.loads(Path(pairs_json).read_text())
        if isinstance(values, dict):
            key = {'train': 'registration_train', 'val': 'registration_val', 'test': 'registration_test'}[split]
            if key not in values:
                raise ValueError(f'Missing {key} in {pairs_json}; provide that key or a plain pair list')
            values = values[key]
    else:
        path = Path(args.dataset_json)
        path = path if path.is_absolute() else Path(args.root_dir) / path
        description = json.loads(path.read_text())
        if split == 'train' and getattr(args, 'train_pair_source', 'registration_train') == 'adjacent':
            names = []
            for case in description.get('training', []):
                name = Path(case['image'] if isinstance(case, dict) else case).name
                names.append(name)
            values = [{'fixed': first, 'moving': second} for first, second in zip(names, names[1:])]
        else:
            key = {'train': 'registration_train', 'val': 'registration_val', 'test': 'registration_test'}[split]
            if key not in description:
                raise ValueError(f'Missing {key} in {path}; provide an explicit pairs JSON')
            values = description[key]
    pairs = clean_pairs(values)
    if ratio != 1:
        count = int(len(pairs) * ratio)
        if count < 1:
            raise ValueError('The chosen ratio selects zero pairs')
        pairs = pairs[:count]
    if limit is not None:
        if limit < 1 or len(pairs) < limit:
            raise ValueError(f'Requested {limit} {split} pairs, but only {len(pairs)} are available')
        pairs = pairs[:limit]
    return pairs


def subjects(pairs):
    return {name for pair in pairs for name in pair.values()}


def check_disjoint(first, second, description):
    overlap = sorted(subjects(first) & subjects(second))
    if overlap:
        raise ValueError(f'{description}: subjects overlap: {overlap}')


def check_pair_files(args, pairs, split, require_labels=True):
    folders = [args.images_dir, args.masks_dir]
    if require_labels:
        folders.append(args.labels_dir)
    missing = [str(Path(args.root_dir) / folder / name) for folder in folders
               for name in sorted(subjects(pairs)) if not (Path(args.root_dir) / folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f'{split}: missing {len(missing)} files:\n' + '\n'.join(missing[:15])
                                + '\nNo pairs were skipped. Use labeled validation pairs for a Dice smoke test.')


def validation_directories(args):
    result = copy.copy(args)
    for attribute, default in (('images_dir', 'imagesVal'), ('masks_dir', 'masksVal'), ('labels_dir', 'labelsVal')):
        setattr(result, attribute, getattr(args, 'val_' + attribute, None) or default)
    return result


def evaluation_directories(args, pairs):
    result = copy.copy(args)
    for attribute, default in (('images_dir', 'imagesTs'), ('masks_dir', 'masksTs'), ('labels_dir', 'labelsTs')):
        setattr(result, attribute, getattr(args, 'test_' + attribute, None) or default)
    return result
