"""Fine-tune a pretrained model on your own images (no labels needed).

    python examples/finetune.py /data/my_dataset runs/my_model --init brain-oasis

/data/my_dataset/imagesTr/ holds the training images, all on one voxel grid. Optional folders: masksTr/, imagesVal/,
masksVal/ and labelsVal/ (with labels, the best epoch is chosen by validation Dice).
"""
import argparse

import votemorph

parser = argparse.ArgumentParser()
parser.add_argument("data"), parser.add_argument("out")
parser.add_argument("--init", default="brain-oasis")
parser.add_argument("--epochs", type=int, default=50)
args = parser.parse_args()

best = votemorph.finetune(args.data, args.out, init=args.init, epochs=args.epochs)
print("Fine-tuned weights:", best)
# Use them like a pretrained model:
#   votemorph.register(fixed, moving, model=str(best))
