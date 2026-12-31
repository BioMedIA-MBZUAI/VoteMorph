"""Command line of VoteMorph: `votemorph register | warp | prepare | train | models | download`."""
import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .zoo import MODELS, available_models, fetch_weights, weights_dir


def _register(args):
    from .api import load_model
    model = load_model(args.model, args.device)
    fixed, moving = args.fixed, args.moving
    if args.prepare:
        from .prepare import prepare_pair
        fixed, moving = prepare_pair(fixed, moving, args.model, Path(args.out) / "prepared", align=args.align)
    result = model.register(fixed, moving, fixed_mask=args.fixed_mask, moving_mask=args.moving_mask,
                            moving_labels=args.moving_labels, fixed_labels=args.fixed_labels,
                            symmetric=args.symmetric, strict=args.strict, precision=args.precision)
    result.save(args.out, report=args.report, fixed=fixed, moving=moving)
    summary = result.summary()
    summary.pop("dice_per_label", None)
    print(json.dumps(summary, indent=2))
    print(f"Results written to {Path(args.out).resolve()}")


def _warp(args):
    import nibabel as nib
    import numpy as np
    from .api import save_like, warp
    out = warp(args.image, args.displacement, labels=args.labels, device=args.device or "cpu")
    save_like(out, nib.load(args.image), args.out, np.int16 if args.labels else np.float32)
    print(f"Written {args.out}")


def _prepare(args):
    from .prepare import prepare_pair
    fixed, moving = prepare_pair(args.fixed, args.moving, args.model, args.out, align=args.align)
    print(f"Written {fixed} and {moving}")


def _train(args):
    from .train import train
    strides = tuple(int(v) for v in args.strides.split(",")) if args.strides else None
    train(args.data, args.out, init=args.init, epochs=args.epochs, lr=args.lr, pairs_per_epoch=args.pairs_per_epoch,
          val_pairs=args.val_pairs, patience=args.patience, device=args.device,
          seed=args.seed, resume=args.resume, precision=args.precision, foreground=args.foreground, strides=strides,
          lam_diff=args.lam_diff, lam_sym=args.lam_sym, lncc_window=args.lncc_window, base_ch=args.base_ch, feat_ch=args.feat_ch)


def _models(args):
    for name in available_models():
        entry = MODELS[name]
        shape, spacing = entry["grid"]
        local = "downloaded" if (weights_dir() / entry["file"]).is_file() else "not downloaded"
        print(f"{name}\n  task:       {entry['task']}\n  trained on: {entry['trained_on']}\n"
              f"  grid:       {'x'.join(map(str, shape))} voxels of {spacing[0]:g} mm\n"
              f"  input:      {entry['expects']}\n  weights:    {entry['file']} ({local})")
    print(f"\nWeights folder: {weights_dir()} (set VOTEMORPH_HOME to change it)")


def _download(args):
    for name in (available_models() if "all" in args.names else args.names):
        print(f"{name}: {fetch_weights(name)}")


def build_parser():
    parser = argparse.ArgumentParser(prog="votemorph", description="VoteMorph deformable image registration")
    parser.add_argument("--version", action="version", version=f"votemorph {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("register", help="register a moving image to a fixed image")
    p.add_argument("--fixed", required=True, help="fixed (target) image, NIfTI")
    p.add_argument("--moving", required=True, help="moving image, NIfTI, on the grid of the fixed image")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--model", default="brain-oasis", help="pretrained model name (see `votemorph models`) or a weights file")
    p.add_argument("--fixed-mask"), p.add_argument("--moving-mask")
    p.add_argument("--moving-labels", help="label map of the moving image; it is warped and saved")
    p.add_argument("--fixed-labels", help="label map of the fixed image; with --moving-labels the Dice is reported")
    p.add_argument("--symmetric", action="store_true", help="average with the inverse of the reverse prediction (two passes)")
    p.add_argument("--prepare", action="store_true", help="first resample both images to the model grid")
    p.add_argument("--align", action="store_true", help="with --prepare: affine-align the moving image to the fixed image (needs antspyx)")
    p.add_argument("--report", action="store_true", help="also write report.html (needs matplotlib)")
    p.add_argument("--no-strict", dest="strict", action="store_false", help="run even if the grid differs from the training grid")
    p.add_argument("--device", help="cuda, cuda:1 or cpu (default: cuda if available)")
    p.add_argument("--precision", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    p.set_defaults(run=_register)

    p = sub.add_parser("warp", help="apply a saved displacement to another image or label map")
    p.add_argument("--image", required=True), p.add_argument("--displacement", required=True, help="displacement.nii.gz written by `votemorph register`")
    p.add_argument("--out", required=True), p.add_argument("--labels", action="store_true", help="nearest-neighbour interpolation")
    p.add_argument("--device")
    p.set_defaults(run=_warp)

    p = sub.add_parser("prepare", help="resample a fixed and a moving image to the grid of a model")
    p.add_argument("--fixed", required=True), p.add_argument("--moving", required=True)
    p.add_argument("--model", default="brain-oasis"), p.add_argument("--out", required=True)
    p.add_argument("--align", action="store_true", help="affine-align the moving image to the fixed image (needs antspyx)")
    p.set_defaults(run=_prepare)

    p = sub.add_parser("train", help="train from scratch, or fine-tune a pretrained model with --init",
                       description="Unsupervised training on a folder with imagesTr/ (and optionally masksTr/, imagesVal/, "
                                   "masksVal/, labelsVal/). All images must be on one voxel grid.")
    p.add_argument("--data", required=True, help="dataset folder")
    p.add_argument("--out", required=True, help="run folder; best.pt is the trained model")
    p.add_argument("--init", help="fine-tune this pretrained model (name or weights file); omit to train from scratch")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, help="learning rate (default 3e-4 from scratch, 1e-4 for fine-tuning)")
    p.add_argument("--pairs-per-epoch", type=int, default=500, help="training pairs drawn at random per epoch")
    p.add_argument("--val-pairs", type=int, default=30, help="validation pairs")
    p.add_argument("--patience", type=int, default=10, help="stop after this many epochs without improvement")
    p.add_argument("--lam-diff", type=float, help="weight of the smoothness term (paper: 5 to 30; higher is smoother)")
    p.add_argument("--lam-sym", type=float, help="weight of the symmetric similarity term (paper: 1)")
    p.add_argument("--lncc-window", type=int, help="window of the local correlation (paper: 7 or 9)")
    p.add_argument("--strides", help="node spacing of the three levels in voxels, e.g. 8,4,2 or 16,8,4 (from scratch only)")
    p.add_argument("--base-ch", type=int, help="encoder width (from scratch only; paper: 24)")
    p.add_argument("--feat-ch", type=int, help="feature width (from scratch only; paper: 48)")
    p.add_argument("--foreground", choices=("nonzero", "above_min", "all"), default="nonzero",
                   help="foreground when no mask files are given: non-zero voxels (skull-stripped MRI), the body (CT), or everything")
    p.add_argument("--seed", type=int, default=42), p.add_argument("--device")
    p.add_argument("--precision", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    p.add_argument("--no-resume", dest="resume", action="store_false", help="start again instead of continuing from last.pt")
    p.set_defaults(run=_train)

    p = sub.add_parser("models", help="list the pretrained models")
    p.set_defaults(run=_models)

    p = sub.add_parser("download", help="download pretrained weights")
    p.add_argument("names", nargs="+", help="model names, or 'all'")
    p.set_defaults(run=_download)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (ValueError, RuntimeError, ImportError, FileNotFoundError) as error:
        sys.exit(f"votemorph: {error}")


if __name__ == "__main__":
    main()
