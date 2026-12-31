"""Download the network code of the baselines whose authors publish it without a license.

The repositories of ModeTv2, GroupMorph, UTSRMorph, TransMatch and OTMorph have no license file, so their code is
not copied into this repository. This script downloads the files from the authors' repository at the commit used for
the paper, applies the small changes listed in `<baseline>/UPSTREAM.json` (stored as `<baseline>/upstream.patch`), and
checks every resulting file against its recorded SHA-256.

    python fetch_upstream.py                # all five baselines
    python fetch_upstream.py ModeTv2 OTMorph

It needs the `patch` command (any Linux or macOS system has it) and internet access. The downloaded files remain the
work of their authors; please respect their terms and cite their papers.
"""
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASELINES = ("ModeTv2", "GroupMorph", "UTSRMorph", "TransMatch", "OTMorph")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(name):
    folder = ROOT / name
    info = json.loads((folder / "UPSTREAM.json").read_text())
    owner_repo = info["repository"].split("github.com/")[1].strip("/")
    base = f"https://raw.githubusercontent.com/{owner_repo}/{info['commit']}/"
    hashes = info["sha256"]
    if all((folder / local).is_file() and sha256(folder / local) == digest for local, digest in hashes.items()):
        print(f"{name}: already complete")
        return
    for local, upstream in info["files"].items():
        target = folder / local
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"{name}: {upstream} -> {local}")
        with urllib.request.urlopen(base + upstream) as response:
            target.write_bytes(response.read().replace(b"\r\n", b"\n"))   # some upstream files use Windows line endings
    patch = folder / "upstream.patch"
    if patch.is_file() and patch.stat().st_size:
        subprocess.run(["patch", "-p1", "--no-backup-if-mismatch", "-i", str(patch)], cwd=folder, check=True,
                       stdout=subprocess.DEVNULL)
    wrong = [local for local, digest in hashes.items() if sha256(folder / local) != digest]
    if wrong:
        raise SystemExit(f"{name}: checksum differs for {', '.join(wrong)}. The authors' repository may have changed.")
    print(f"{name}: {len(hashes)} files ready")


if __name__ == "__main__":
    names = sys.argv[1:] or BASELINES
    unknown = [name for name in names if name not in BASELINES]
    if unknown:
        raise SystemExit(f"Unknown baseline: {', '.join(unknown)}. Choose from: {', '.join(BASELINES)}")
    for name in names:
        fetch(name)
