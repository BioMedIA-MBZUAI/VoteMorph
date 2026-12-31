"""Summarize VoteMorph sweep runs: the best validation Dice of each run, with the regularity of that epoch.

Usage: python summarize_sweep.py EXPERIMENT_DIR/sweep
       python summarize_sweep.py EXPERIMENT_DIR/regsweep
"""
import argparse
import csv
from pathlib import Path

FOLD = 'validation_nonpositive_jacobian'
CELL = 'validation_cell_fold_fraction_brain'
SDLOGJ = 'validation_log_jacobian_std_positive_brain'


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def describe(row):
    def show(key, scale=1, digits=4):
        value = number(row.get(key))
        return f'{scale * value:.{digits}f}' if value is not None else 'n/a'
    return [show('validation_dice'), row['epoch'], show(FOLD, 100, 3), show(CELL, 100, 2), show(SDLOGJ, 1, 3)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sweep_dir')
    args = parser.parse_args()
    rows = []
    for history in sorted(Path(args.sweep_dir).glob('*/training/history.csv')):
        with history.open() as handle:
            epochs = [row for row in csv.DictReader(handle) if number(row.get('validation_dice')) is not None]
        if epochs:
            rows.append((history.parent.parent.name, max(epochs, key=lambda row: number(row['validation_dice']))))
    if not rows:
        print(f'No validated sweep runs under {args.sweep_dir}')
        return
    columns = ['Dice', 'epoch', 'fold%', 'cellB%', 'SDlogJ']
    widths = [7, 5, 7, 7, 6]
    cells = lambda values: ' '.join(f'{v:>{w}s}' for v, w in zip(values, widths))
    print(f'{"run":16s} {cells(columns)}')
    for name, best in sorted(rows, key=lambda r: -number(r[1]['validation_dice'])):
        print(f'{name:16s} {cells(describe(best))}')
    print('\nEach row is the epoch with the best validation Dice of that run. fold% = mean validation non-positive Jacobian '
          '(whole grid); cellB% = folded cells touching the brain mask; SDlogJ = std of log Jacobian over positive brain '
          'voxels (n/a: not logged by this run).')


if __name__ == '__main__':
    main()
