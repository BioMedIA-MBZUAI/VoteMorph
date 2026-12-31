"""Pretrained VoteMorph models: what each one expects and where its weights are."""
import hashlib
import os
import urllib.request
from pathlib import Path

# Base address of the released weight files. It can be replaced with the environment variable
# VOTEMORPH_WEIGHTS_URL (for a mirror) and is ignored when the file is already in the weights folder.
WEIGHTS_URL = "https://huggingface.co/VoteMorph/VoteMorph/resolve/main"

# name -> description of a released model. "grid" is the voxel grid of the training data (shape, spacing in mm).
# The sha256 values are filled in by tools/export_weights.py.
MODELS = {
    "brain-oasis": dict(
        file="votemorph_brain_oasis.pt", sha256="a1aff0e510301afea99cbf7788ee9cce6f82286725e70683bbafaac6fb420096",
        task="Inter-subject brain T1-weighted MRI", trained_on="OASIS (Learn2Reg release), 314 training pairs", orientation="RAS",
        grid=((160, 224, 192), (1.0, 1.0, 1.0)), foreground="nonzero",
        expects="Skull-stripped, bias-corrected T1-weighted images, affinely aligned to a common space."),
    "brain-lpba40": dict(
        file="votemorph_brain_lpba40.pt", sha256="0965635d67de46d25b1b18b04cb9598b22c4ee21c921980e66878a8b472f25ed",
        task="Inter-subject brain T1-weighted MRI", trained_on="LPBA40, 552 training pairs", orientation="LPS",
        grid=((160, 192, 160), (1.0, 1.0, 1.0)), foreground="nonzero",
        expects="Skull-stripped T1-weighted images, rigidly aligned to MNI305 (LPBA40 delineation space)."),
    "brain-mindboggle": dict(
        file="votemorph_brain_mindboggle.pt", sha256="ba6b1bb189e7665f63c641ce4ca5fd3dc3ed62611b9d39379637b32f83280de1",
        task="Inter-subject brain T1-weighted MRI", trained_on="Mindboggle-101 (NKI-RS-22 and NKI-TRT-20), 1056 training pairs", orientation="LAS",
        grid=((160, 192, 160), (1.0, 1.0, 1.0)), foreground="nonzero",
        expects="Skull-stripped T1-weighted images, affinely aligned to MNI152."),
    "abdomen-ct": dict(
        file="votemorph_abdomen_ct.pt", sha256="d950f467ea9ecd6e0533c6f319458f1a29228f219a6b611b0553ce68847e871b",
        task="Inter-subject abdominal CT", trained_on="Learn2Reg Abdomen CT-CT, 240 training pairs", orientation="RAS",
        grid=((192, 160, 256), (2.0, 2.0, 2.0)), foreground="above_min", clip=(-300.0, 300.0),
        expects="Abdominal CT in Hounsfield units, resampled to 2 mm as in Learn2Reg Abdomen CT-CT."),
}


def available_models():
    return sorted(MODELS)


def weights_dir():
    return Path(os.environ.get("VOTEMORPH_HOME", Path.home() / ".cache" / "votemorph")).expanduser()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_weights(name, progress=True):
    """Return the local path of a model's weights, downloading them once if they are not there yet.

    `name` is a model name from `available_models()` or the path of a weights file.
    """
    if name not in MODELS:
        path = Path(name).expanduser()
        if path.is_file():
            return path
        raise ValueError(f"Unknown model '{name}'. Use a weights file or one of: {', '.join(available_models())}")
    entry = MODELS[name]
    path = weights_dir() / entry["file"]
    if not path.is_file():
        url = os.environ.get("VOTEMORPH_WEIGHTS_URL", WEIGHTS_URL).rstrip("/") + "/" + entry["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if progress:
            print(f"Downloading {entry['file']} to {path.parent} ...", flush=True)
        temporary = path.with_suffix(".part")
        try:
            urllib.request.urlretrieve(url, temporary)
        except Exception as error:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"Could not download {url}. Download the file by hand and put it in {path.parent}, "
                               f"or set VOTEMORPH_HOME to the folder that holds it.") from error
        os.replace(temporary, path)
    if entry["sha256"] and sha256(path) != entry["sha256"]:
        raise RuntimeError(f"{path} does not match the released file (checksum differs). Delete it and download again.")
    return path
