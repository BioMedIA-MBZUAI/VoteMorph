"""Register every image of a folder to one fixed image (the model is loaded once).

    python examples/register_folder.py fixed.nii.gz /data/subjects out/ --model brain-oasis
"""
import argparse
from pathlib import Path

import votemorph

parser = argparse.ArgumentParser()
parser.add_argument("fixed"), parser.add_argument("folder"), parser.add_argument("out")
parser.add_argument("--model", default="brain-oasis")
args = parser.parse_args()

model = votemorph.load_model(args.model)
for moving in sorted(Path(args.folder).glob("*.nii*")):
    result = model.register(args.fixed, moving)
    result.save(Path(args.out) / moving.name.split(".")[0])
    print(f"{moving.name}: {result.seconds:.1f} s, folded voxels {result.folding_percent:.3f}%")
