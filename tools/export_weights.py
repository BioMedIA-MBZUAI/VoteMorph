"""Turn training checkpoints of the research code into release weight files and record their checksums in zoo.py.

    python tools/export_weights.py --out ../weights brain-oasis=/path/to/best.pt ...
A release file holds only what inference needs: the model configuration, the preprocessing and the parameters.
"""
import argparse
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from votemorph import zoo  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("items", nargs="+", help="name=checkpoint")
args = parser.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
source = Path(zoo.__file__)
text = source.read_text()
for item in args.items:
    name, checkpoint = item.split("=", 1)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    pre = payload["config"]["preprocessing"]
    keep = {k: pre[k] for k in ("prealign", "normalization", "native_shape", "fixed_basis")}
    release = dict(votemorph_weights=1, name=name, model=payload["config"]["model"], preprocessing=keep,
                   loss=payload["config"]["loss"],
                   epoch=int(payload["epoch"]), state_dict=payload["state_dict"])
    path = out / zoo.MODELS[name]["file"]
    torch.save(release, path)
    digest = zoo.sha256(path)
    pattern = r'(file="%s", sha256=")[0-9a-f]*(")' % re.escape(zoo.MODELS[name]["file"])
    text, count = re.subn(pattern, r"\g<1>%s\g<2>" % digest, text)
    assert count == 1, name
    print(f"{name}: {path} {path.stat().st_size / 2**20:.1f} MiB sha256 {digest}")
source.write_text(text)
