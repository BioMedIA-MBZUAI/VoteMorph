import json
from pathlib import Path


def make_pair_dicts(root_dir, images_dir='imagesTr', masks_dir='masksTr', labels_dir='labelsTr'):
    root = Path(root_dir)
    names = [p.name for p in sorted((root / images_dir).iterdir())
             if p.name.endswith(('.nii', '.nii.gz')) and (root / masks_dir / p.name).is_file()
             and (root / labels_dir / p.name).is_file()]
    return [{'fixed': first, 'moving': second} for first, second in zip(names, names[1:])]


class RegistrationDescription:
    def __init__(self, root_dir, description='dataset.json'):
        path = Path(description)
        path = path if path.is_absolute() else Path(root_dir) / path
        self.description = json.loads(path.read_text())

    def pairs(self, split):
        from pair_selection import clean_pairs
        return clean_pairs(self.description['registration_' + split])

    def get_training_pairs_ratio(self, ratio=1.0):
        if not 0 < ratio <= 1:
            raise ValueError('Pair ratio must be in (0,1]')
        pairs = self.pairs('train')
        count = int(len(pairs) * ratio)
        if count < 1:
            raise ValueError('The ratio selects no pairs')
        return pairs[:count]
