# OTMorph baseline

**OTMorph: Unsupervised Multi-Domain Abdominal Medical Image Registration Using Neural Optimal Transport**  
B. Kim, Y. Zhuang, T. S. Mathai, R. M. Summers, IEEE Transactions on Medical Imaging, 2024 (IEEE Xplore document 10621700)

Official code: https://github.com/boahK/OTMorph (commit `5e22b2b83922`, 2024-12-24).

## Models

`OTMorph`: transport network T = UNet(1, 1, base 32); registration network G = VoxelMorph-style U-Net, encoder 16-32-32-32-32, decoder 32-32-32-8-8-3, diffeomorphic (7 squaring steps); critic f = ResNet_D(128). G receives [T(moving), fixed] and warps the original moving image.

## Vendored files

| Here | Upstream |
|---|---|
| `network/networks.py` | `models/networks.py` |
| `network/network_unet.py` | `models/network_unet.py` |
| `network/network_resnet.py` | `models/network_resnet.py` |

Every change to an upstream file is marked `# PATCH` in the code:

- network/networks.py: the sampling grid follows the input's device (was `torch.cuda.FloatTensor`); the `data_parallel` branch is removed (single device).
- network/network_resnet.py: the critic's last layer was `Linear(nf0*2*10*10, 1)`, fixed to the official 320x320x48 crops; it is now sized from the training grid (`spatial_size`).
- The training step (official OTMorph_model.py) is in model_adapter.py, see below.

## Settings

- Training step, as in the official `optimize_parameters`: generator loss MSE(T(m), m) - f(T(m)) + α·(similarity + λ·diffusion) with f frozen, α = 10 (`--ot-alpha`); every 100 iterations (`--ot-steps`) the critic minimises f(T(m)) - f(fixed) with T frozen. One Adam (lr 2e-4, weight decay 1e-10) replaces the official two with the same settings; that is equivalent because Adam's state is per parameter and the critic gets gradients only on its update iterations. The critic's gradient is computed from T before that iteration's update (upstream: after), so the two networks are updated simultaneously.
- λ = 2, the official `--loss_lambda`: every recipe passes `--model-smooth-weight OTMorph=2`, which overrides the shared smoothness weight for OTMorph only.
- BatchNorm in T runs in eval mode at validation and test (running statistics), like every other network here; the official test script leaves it in training mode.
- Memory: about 31 GiB (AbdomenMRCT) and 36 GiB (OASIS) peak during training, including a critic step. Needs a 40-48 GB GPU.

## How it runs here

The shared baseline framework (the same files as in every other learned-baseline folder) does the data loading, training loop, validation, checkpoint selection (`best.pt`), testing and metrics. Only `model_adapter.py` and `network/` are model-specific. Run it like any other learned baseline:

```bash
cd task_recipes && source baseline_env.sh OASIS
BL_DETERMINISTIC=OTMorph BL_PROBABILISTIC= bash $RECIPE baselines
```

Study-wide rules apply as for every baseline (`BASELINE_SETTINGS.md` §1): the shared similarity (`--sim-loss`, LNCC for brain, MIND for the abdomen) and smoothness weight (`--smooth-weight`, `BL_SMOOTH`), Dice weight per track, robust intensity normalization, batch size 1, up to 200 epochs with early stopping after 10 validation checks.

## Licence

The upstream repository has no LICENSE file. The code is used unchanged apart from the patches above, for research comparison only, with the paper cited.
