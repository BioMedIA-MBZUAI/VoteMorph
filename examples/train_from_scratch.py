"""Train VoteMorph from scratch with the architecture and loss of the paper.

    python examples/train_from_scratch.py /data/my_dataset runs/my_model --strides 8 4 2 --lam-diff 30

Choose the node spacing for the size of the deformations: 8 4 2 for images that are already well aligned (brain MRI
after affine alignment), 16 8 4 for larger deformations (abdomen). A higher --lam-diff gives smoother fields.
"""
import argparse

import votemorph

parser = argparse.ArgumentParser()
parser.add_argument("data"), parser.add_argument("out")
parser.add_argument("--strides", type=int, nargs=3, default=(8, 4, 2))
parser.add_argument("--lam-diff", type=float, default=30.0)
parser.add_argument("--epochs", type=int, default=200)
args = parser.parse_args()

best = votemorph.train(args.data, args.out, strides=tuple(args.strides), lam_diff=args.lam_diff, epochs=args.epochs)
print("Trained weights:", best)
