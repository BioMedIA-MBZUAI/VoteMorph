"""Create a registration pair JSON from the images in one folder.

Modes
  all      every ordered pair (A,B), A != B                              (small test sets: LPBA40, Mindboggle)
  random   N distinct ordered pairs, seeded                               (large training sets: OASIS)
  adjacent consecutive images in sorted order                             (Learn2Reg-style OASIS pairs)
  cross    moving images matching --moving-glob vs fixed matching --fixed-glob (CT -> MR)
           add --same-case to keep only pairs whose --case-regex groups match (intra-patient)

Usage: python make_pairs.py IMAGES_DIR --key registration_test --mode all --output registration_test.json
       python make_pairs.py imagesTr --key registration_train --mode cross --moving-glob '*_0001.nii.gz' \
           --fixed-glob '*_0000.nii.gz' --output registration_train.json
"""
import argparse
import itertools
import json
import random
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('images_dir')
    parser.add_argument('--key', required=True, choices=('registration_train', 'registration_val', 'registration_test'))
    parser.add_argument('--mode', required=True, choices=('all', 'random', 'adjacent', 'cross'))
    parser.add_argument('--output', required=True)
    parser.add_argument('--glob', default='*.nii*', help='Images considered by all/random/adjacent')
    parser.add_argument('--pairs-num', type=int, help='random mode: number of ordered pairs')
    parser.add_argument('--moving-glob', help='cross mode: moving images, e.g. CT')
    parser.add_argument('--fixed-glob', help='cross mode: fixed images, e.g. MR')
    parser.add_argument('--same-case', action='store_true', help='cross mode: only pairs from the same case')
    parser.add_argument('--case-regex', default=r'(\d{4})_\d{4}\.nii', help='cross mode: regex whose group 1 is the case ID')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    folder = Path(args.images_dir)
    names = sorted(p.name for p in folder.glob(args.glob))
    if args.mode == 'cross':
        if not (args.moving_glob and args.fixed_glob):
            parser.error('cross mode needs --moving-glob and --fixed-glob')
        moving = sorted(p.name for p in folder.glob(args.moving_glob))
        fixed = sorted(p.name for p in folder.glob(args.fixed_glob))
        case = lambda name: (re.search(args.case_regex, name) or [None, name])[1]
        pairs = [(f, m) for m in moving for f in fixed if not args.same_case or case(m) == case(f)]
    elif len(names) < 2:
        parser.error(f'Need at least two images in {folder}')
    elif args.mode == 'adjacent':
        pairs = list(zip(names, names[1:]))
    else:
        pairs = [(f, m) for f, m in itertools.permutations(names, 2)]
        if args.mode == 'random':
            if not args.pairs_num or args.pairs_num > len(pairs):
                parser.error(f'random mode needs 1 <= --pairs-num <= {len(pairs)}')
            pairs = random.Random(args.seed).sample(pairs, args.pairs_num)
    if not pairs:
        raise SystemExit('No pairs produced; check globs and --case-regex')
    Path(args.output).write_text(json.dumps({args.key: [{'fixed': f, 'moving': m} for f, m in pairs]}, indent=1))
    print(f'{len(pairs)} pairs -> {args.output}')


if __name__ == '__main__':
    main()
