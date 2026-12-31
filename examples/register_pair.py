"""Register one pair with a pretrained model and save all outputs.

    python examples/register_pair.py fixed.nii.gz moving.nii.gz result/ --model brain-oasis
"""
import argparse

import votemorph

parser = argparse.ArgumentParser()
parser.add_argument("fixed"), parser.add_argument("moving"), parser.add_argument("out")
parser.add_argument("--model", default="brain-oasis")
args = parser.parse_args()

result = votemorph.register(args.fixed, args.moving, model=args.model)
result.save(args.out, report=True, fixed=args.fixed, moving=args.moving)
print(result.summary())
