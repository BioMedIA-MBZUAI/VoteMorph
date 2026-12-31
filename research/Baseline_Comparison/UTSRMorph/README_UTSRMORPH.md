# UTSRMorph baseline

**UTSRMorph: A Unified Transformer and Superresolution Network for Unsupervised Medical Image Registration**  
R. Zhang et al., IEEE Transactions on Medical Imaging 44, 2025. doi:10.1109/TMI.2024.3467919

Official code: https://github.com/Runshi-Zhang/UTSRMorph (commit `7c9508d5281d`, 2025-08-22).

## Models

`UTSRMorph` (embed 96, depths 2-2-4-2, heads 4-4-8-8; the paper's main model), `UTSRMorph-Small` (48, 2-2-2-2, 4-4-4-4; used by the official OASIS script), `UTSRMorph-Large` (128, 2-2-18-2, 4-4-8-16).

## Vendored files

| Here | Upstream |
|---|---|
| `network/UTSRMorph.py` | `models_oasis/UTSRMorph.py` |
| `network/configs_UTSRMorph.py` | `models_oasis/configs_UTSRMorph.py` |

Every change to an upstream file is marked `# PATCH` in the code:

- network/UTSRMorph.py: package-relative import of the configs (was `models_oasis.configs_UTSRMorph`).
- network/UTSRMorph.py: the sinusoidal position embedding (unused, `spe=False`) no longer calls `.cuda()`.
- network/UTSRMorph.py: `grid_sample(..., align_corners=True)` in SpatialTransformer. The coordinates are normalised with 2(x/(n-1) - 0.5), the align_corners=True convention, which every other baseline here uses; upstream (like its TransMorph source at that commit) passed False, so its own warp was shifted by up to half a voxel from the field the framework evaluates.
- network/configs_UTSRMorph.py: UTSRMorph-Large embed_dim 160 -> 128, as in the paper (Table I) and the authors' models_abdomen config.

## Settings

- Window size = padded grid / 32 (OASIS (5, 7, 6), LPBA40/Mindboggle101 (5, 6, 5), AbdomenMRCT (6, 5, 6), the last equal to the authors' abdomen config), the same rule as TransMorph.
- Loss: similarity + λ·diffusion (official `Grad3d(penalty='l2')` on the full-resolution field). Paper: LNCC window 9 (brain) or MI (MR-CT), λ = 1.
- Optimizer: Adam, amsgrad, weight decay 0; lr 1e-4 on the brain datasets and 2e-4 on AbdomenMRCT, as in the paper (`abdomen_ctmr.sh` passes `--model-lr UTSRMorph=0.0002`).
- Not reproduced: the official scripts swap moving and fixed with probability 0.5 each iteration; here pairs are used as listed, like every other method.

## How it runs here

The shared baseline framework (the same files as in every other learned-baseline folder) does the data loading, training loop, validation, checkpoint selection (`best.pt`), testing and metrics. Only `model_adapter.py` and `network/` are model-specific. Run it like any other learned baseline:

```bash
cd task_recipes && source baseline_env.sh OASIS
BL_DETERMINISTIC=UTSRMorph BL_PROBABILISTIC= bash $RECIPE baselines
```

Study-wide rules apply as for every baseline (`BASELINE_SETTINGS.md` §1): the shared similarity (`--sim-loss`, LNCC for brain, MIND for the abdomen) and smoothness weight (`--smooth-weight`, `BL_SMOOTH`), Dice weight per track, robust intensity normalization, batch size 1, up to 200 epochs with early stopping after 10 validation checks.

## Licence

The upstream repository has no LICENSE file. The code is used unchanged apart from the patches above, for research comparison only, with the paper cited.
