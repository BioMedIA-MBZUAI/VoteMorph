# GroupMorph baseline

**GroupMorph: Medical Image Registration via Grouping Network With Contextual Fusion**  
IEEE Transactions on Medical Imaging, 2024 (IEEE Xplore document 10530124, doi:10.1109/TMI.2024.3400603)

Official code: https://github.com/TVayne/GroupMorph (commit `44b240638818`, 2025-07-16).

## Models

`GroupMorph`: 8 basic channels, groups (4, 2, 2) per level (official train.py).

## Vendored files

| Here | Upstream |
|---|---|
| `network/Net.py` | `Model/Net.py` |
| `network/Function.py` | `Model/Function.py` |

Every change to an upstream file is marked `# PATCH` in the code:

- network/Net.py: `from thop import profile` removed (only used by the file's `__main__`); `smoothloss` copied in verbatim from Model/Loss.py, which is not vendored.
- network/Net.py: the spatial transformer is not moved with `.cuda()` in `__init__`.
- network/Function.py: the sampling grid is built on the field's device (was built on the CPU and moved with `.cuda()` on every call).
- network/Function.py: `grid_sample(..., align_corners=True)`. The coordinates are normalised with 2(x/(n-1) - 0.5), which is the align_corners=True convention; upstream left the default (False), so every warp was shifted by up to half a voxel. The framework's evaluation warp uses align_corners=True, so training and testing now agree.

## Settings

- Grid divisible by 8 (the framework pads to 16).
- Loss: similarity + λ·(sum over the four levels of the network's own `smoothloss` of each level's field), as in the official train.py (smooth 1, NCC, Dice 1).
- Optimizer: Adam, lr 1e-4 (official default).
- With groups (4, 2, 2), the two extra branches of levels 4 and 2 (conv3, conv4) are never used, as upstream; they get no gradient.

## How it runs here

The shared baseline framework (the same files as in every other learned-baseline folder) does the data loading, training loop, validation, checkpoint selection (`best.pt`), testing and metrics. Only `model_adapter.py` and `network/` are model-specific. Run it like any other learned baseline:

```bash
cd task_recipes && source baseline_env.sh OASIS
BL_DETERMINISTIC=GroupMorph BL_PROBABILISTIC= bash $RECIPE baselines
```

Study-wide rules apply as for every baseline (`BASELINE_SETTINGS.md` §1): the shared similarity (`--sim-loss`, LNCC for brain, MIND for the abdomen) and smoothness weight (`--smooth-weight`, `BL_SMOOTH`), Dice weight per track, robust intensity normalization, batch size 1, up to 200 epochs with early stopping after 10 validation checks.

## Licence

The upstream repository has no LICENSE file. The code is used unchanged apart from the patches above, for research comparison only, with the paper cited.
