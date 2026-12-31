import argparse
import importlib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description="Check Python imports and a small tensor operation on the requested device")
    parser.add_argument("--device", default="cuda", help="cpu, cuda, or cuda:0")
    parser.add_argument("--with-ants", action="store_true", help="Require ANTsPy for rigid prealignment or an ANTs-dependent conventional backend")
    args = parser.parse_args()
    baseline = (Path(__file__).resolve().parent / "run_baselines.py").is_file()
    packages = [("torch", "torch"), ("numpy", "numpy"), ("scipy", "scipy"),
                ("nibabel", "nibabel"), ("filelock", "filelock"),
                ("matplotlib", "matplotlib"), ("scikit-image", "skimage")]
    if baseline:
        packages += [("ml-collections", "ml_collections"), ("timm", "timm"),
                     ("einops", "einops"), ("future", "future")]
    if args.with_ants:
        packages.append(("antspyx", "ants"))
    errors = []
    print(f"Python: {sys.version.split()[0]} | executable: {sys.executable}")
    print(f"Project: {'Baseline_Comparison' if baseline else 'VoteMorph'} | device: {args.device}")
    print(f"{'Package':<22} {'Version':<20} Import")
    print("-" * 62)
    if sys.version_info < (3, 10):
        errors.append("Python 3.10 or newer is required")
    for distribution, module in packages:
        try:
            importlib.import_module(module)
            try:
                installed = version(distribution)
            except PackageNotFoundError:
                installed = "unknown"
            print(f"{distribution:<22} {installed:<20} OK")
        except Exception as error:
            print(f"{distribution:<22} {'unavailable':<20} FAILED")
            errors.append(f"{distribution}: {type(error).__name__}: {error}")
    try:
        import torch
        device = torch.device(args.device)
        if device.type not in ("cuda", "cpu"):
            raise ValueError("Use cpu or cuda")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment")
        value = torch.ones(8, device=device)
        if (value * 2).sum().item() != 16:
            raise RuntimeError("Unexpected tensor-operation result")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            info = torch.cuda.get_device_properties(device)
            print(f"GPU: {info.name} | total memory: {info.total_memory / 1024**3:.2f} GiB")
        print(f"Tensor operation on {device}: OK | PyTorch CUDA build: {torch.version.cuda}")
    except Exception as error:
        errors.append(f"Device check: {type(error).__name__}: {error}")
    if errors:
        print("\nEnvironment check failed:")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("\nEnvironment check passed. Run the model smoke test next; this does not validate model training or external executables.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
