"""Write label_ids.json (background 0 first) from the union of label values in one or more label folders.

Usage: python make_label_ids.py DATASET_ROOT/labelsTr DATASET_ROOT/labelsVal DATASET_ROOT/labelsTs \
           --output DATASET_ROOT/label_ids.json [--keep 1002-1035,2002-2035] [--drop 24]
"""
import argparse
import json
from pathlib import Path


def ranges(text):
    values = set()
    for part in filter(None, (text or '').split(',')):
        low, _, high = part.partition('-')
        values.update(range(int(low), int(high or low) + 1))
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folders', nargs='+')
    parser.add_argument('--output', required=True)
    parser.add_argument('--keep', help='Only keep these IDs, e.g. 1002-1035,2002-2035 (Mindboggle DKT cortex)')
    parser.add_argument('--drop', help='Remove these IDs, e.g. 24 (CSF)')
    args = parser.parse_args()
    import nibabel as nib
    import numpy as np
    found = set()
    files = [path for folder in args.folders for path in sorted(Path(folder).glob('*.nii*'))]
    if not files:
        raise SystemExit('No label files found')
    for path in files:
        found.update(int(v) for v in np.unique(np.asarray(nib.load(str(path)).dataobj)))
    found.discard(0)
    if args.keep:
        found &= ranges(args.keep)
    found -= ranges(args.drop)
    labels = [0, *sorted(found)]
    Path(args.output).write_text(json.dumps(labels))
    print(f'{len(files)} files, {len(labels) - 1} foreground labels -> {args.output}')
    print('Note: labels absent from this list must not appear in the label files; '
          'map them to 0 beforehand or keep them in the list.')


if __name__ == '__main__':
    main()
