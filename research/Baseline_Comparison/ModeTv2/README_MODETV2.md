# ModeTv2 baseline

**ModeTv2: GPU-accelerated Motion Decomposition Transformer for Pairwise Optimization in Medical Image Registration**  
H. Wang, Z. Wang, D. Ni, Y. Wang, Medical Image Analysis, 2025, 103862. doi:10.1016/j.media.2025.103862

Official code: https://github.com/ZAX130/ModeTv2 (commit `aa91fa19c590`, 2025-11-19).

## Models

`ModeTv2` (small: 8 first-layer channels, head dim 6, heads 8-4-2-1-1; official train.py), `ModeTv2-Large` (32 channels, head dim 12, heads 32-16-8-4-1; paper), `ModeTv2-diff` and `ModeTv2-diff-Large` (the same with scaling-and-squaring integration at each level, models_cuda_diff.py).

## Vendored files

| Here | Upstream |
|---|---|
| `network/models_cuda.py` | `models_cuda.py` |
| `network/models_cuda_diff.py` | `models_cuda_diff.py` |
| `network/functional.py` | `functional.py` |
| `modet/` | `modet/ (CUDA extension sources)` |

Every change to an upstream file is marked `# PATCH` in the code:

- network/models_cuda.py, models_cuda_diff.py: package-relative import of `functional`; models_cuda.py: explicit `indexing='ij'` in one meshgrid (the old default).
- network/functional.py: the compiled `modet` extension is optional. Without it (or on the CPU) the operator runs as `modet_torch`, a pure-PyTorch version with the same indexing as `modet_fw_kernel` (checked against a literal transcription of the kernel and by gradcheck: `tests_revision`). It uses more memory and time than the extension; the results are the same.
- network/functional.py: `ctx.saved_variables` -> `ctx.saved_tensors` (removed from current PyTorch).

## Settings

- Grid divisible by 16.
- Loss: similarity + λ·diffusion (official `Grad3d(penalty='l2')`). Paper: NCC; λ = 1 (LPBA pyramid, Mindboggle), 0.5 (abdomen CT).
- Optimizer: Adam, amsgrad, weight decay 0, lr 1e-4 (paper and official train.py).
- Optional speed-up: build the CUDA extension (`cd ModeTv2/modet && pip install .`). It needs a system CUDA toolkit whose major version matches PyTorch's.

## How it runs here

The shared baseline framework (the same files as in every other learned-baseline folder) does the data loading, training loop, validation, checkpoint selection (`best.pt`), testing and metrics. Only `model_adapter.py` and `network/` are model-specific. Run it like any other learned baseline:

```bash
cd task_recipes && source baseline_env.sh OASIS
BL_DETERMINISTIC=ModeTv2 BL_PROBABILISTIC= bash $RECIPE baselines
```

Study-wide rules apply as for every baseline (`BASELINE_SETTINGS.md` §1): the shared similarity (`--sim-loss`, LNCC for brain, MIND for the abdomen) and smoothness weight (`--smooth-weight`, `BL_SMOOTH`), Dice weight per track, robust intensity normalization, batch size 1, up to 200 epochs with early stopping after 10 validation checks.

## Licence

The upstream repository has no LICENSE file. The code is used unchanged apart from the patches above, for research comparison only, with the paper cited.
