import json
import math
import os
from pathlib import Path


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0., best=None, bad_epochs=0):
        if patience < 0 or min_delta < 0 or bad_epochs < 0:
            raise ValueError('Invalid early stopping settings')
        self.patience, self.min_delta = patience, min_delta
        self.best = float('-inf') if best is None else float(best)
        self.bad_epochs = int(bad_epochs)

    def update(self, value):
        if not math.isfinite(value):
            raise FloatingPointError('Validation Dice is not finite')
        improved = value > self.best + self.min_delta
        if improved:
            self.best, self.bad_epochs = float(value), 0
        else:
            self.bad_epochs += 1
        return improved

    @property
    def stopped(self):
        return self.patience > 0 and self.bad_epochs >= self.patience

    def state_dict(self):
        return dict(best=self.best, bad_epochs=self.bad_epochs, patience=self.patience, min_delta=self.min_delta)


from result_schema import atomic_json


def split_arguments(args):
    from pair_selection import validation_directories, evaluation_directories
    if args.split == 'val':
        return validation_directories(args)
    if args.split == 'test':
        return evaluation_directories(args, [])
    return args


# Fields of run_config['preprocessing'] and ['data_locations'], the same as VoteMorph's inference run_config.
PREPROCESSING_KEYS = ('prealign', 'normalization', 'seed', 'native_shape', 'fixed_basis', 'label_ids', 'spatial_units')


def data_locations(selected):
    """Folders actually read for the evaluated split (after split_arguments), not the raw training arguments."""
    return {'root_dir': str(Path(selected.root_dir).resolve()), 'images_dir': selected.images_dir,
            'masks_dir': selected.masks_dir, 'labels_dir': selected.labels_dir}


def legacy_bad_validations(rows, best, completed_epoch):
    validated = [row for row in rows if row.get('validation_dice') and int(row['epoch']) <= completed_epoch]
    best_epoch = min((int(row['epoch']) for row in validated if float(row['validation_dice']) == best), default=0)
    return sum(int(row['epoch']) > best_epoch for row in validated)
