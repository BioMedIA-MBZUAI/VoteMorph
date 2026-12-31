# TransMatch baseline

**TransMatch: A Transformer-Based Multilevel Dual-Stream Feature Matching Network for Unsupervised Deformable Image Registration**
Z. Chen, Y. Zheng, J. C. Gee. IEEE Transactions on Medical Imaging 43(1):15–27, 2024 (IEEE Xplore document 10158729, doi:10.1109/TMI.2023.3288136).

Official code: https://github.com/tzayuan/TransMatch_TMI (commit `cb30a9c6a736`, 2025-04-04). The README states an MIT licence; the repository has no LICENSE file.

## Model

`TransMatch`: two Swin streams (LWSA: patch 4, embed 96, depths 2-2-4-2, heads 4-4-8-8) encode the moving and fixed images separately. A local-window cross-attention module (LWCA: 2 blocks, 4 heads) matches the two at each of the four levels, in both directions. A convolutional decoder fuses both matched features at every level and predicts a dense displacement. The window is the grid divided by 32: the paper's 5×6×7 is 160×192×224 / 32, and the official LPBA40 (5, 6, 5) and SR-REG (6, 7, 6) configs follow the same rule.

| Dataset | Padded grid | Window |
|---|---|---|
| OASIS | 160×224×192 | (5, 7, 6) |
| LPBA40, Mindboggle101 | 160×192×160 | (5, 6, 5) |
| AbdomenMRCT | 192×160×192 | (6, 5, 6) |

## Vendored files

| Here | Upstream |
|---|---|
| `network/TransMatch.py` | `Models/TransMatch.py` |
| `network/LWSA.py`, `network/basic_LWSA.py` | `Models/LWSA.py`, `Models/basic_LWSA.py` |
| `network/LWCA.py`, `network/basic_LWCA.py` | `Models/LWCA.py`, `Models/basic_LWCA.py` |
| `network/Decoder.py`, `network/Conv3dReLU.py` | `Models/Decoder.py`, `Models/Conv3dReLU.py` |
| `network/configs_TransMatch.py` | `utils/configs_TransMatch.py` |

`Models/` is the mono-modal version used by the official `Train.py`. The repository's `transmatch/` folder is the same network with the warp inside the model, prepared for the multi-modal SR-REG example.

Every change to an upstream file is marked `# PATCH` in the code:

- network/*.py: package-relative imports (were `Models.<module>` and `utils.configs_TransMatch`).
- network/TransMatch.py: optional `config` argument, so the window can follow the grid. Without it the official LPBA40 config is used as before.

`Models/STN.py` is not vendored. The model returns only the displacement (in voxels), and `model_adapter.py` warps the moving image with the framework's warp (`align_corners=True`), the same warp used for evaluation. The official STN normalises coordinates with 2(x/(n−1) − 0.5) but calls `grid_sample` with the default `align_corners=False`, so its warp is half a voxel off from the field it is given.

### Kept as released

- **Shared encoder weights.** The forward pass encodes both images with `moving_lwsa`. `fixed_lwsa` is built but never called. The paper says each image goes into "a separate stream branch, and each branch performs feature extraction independently". That holds with shared weights, and the paper never says the weights are separate, so the released behaviour is kept.
- **Unused modules.** `c2`, `up4`, the second LWSA convolutions and one of the two input convolutions of each decoder block are built but never used.

So the checkpoint holds **112.4 M parameters**, of which **70.8 M** are used (OASIS grid). The 41.6 M unused parameters receive no gradient and do not affect the output. The framework's profilers count all built parameters, so quote 70.8 M when comparing model sizes.

## Settings

| | Here | Paper (Sec. IV-C) / official code |
|---|---|---|
| Similarity | study LNCC, window 9 (brain) | LNCC, window 9 (or MSE) |
| Regularizer | λ · mean squared forward differences of the displacement (official `gradient_loss`, l2) | same |
| λ | 4 on inter-subject brain via `--model-smooth-weight TransMatch=4` (`brain_inter.sh`); shared value elsewhere | 4 with LNCC, 0.04 with MSE ("set to its optimal value through parameter tuning") |
| Optimizer | Adam, amsgrad, weight decay 0, lr 4e-4 (parser default) | lr 4e-4 (paper); Adam amsgrad, weight decay 0 (`Train.py`) |
| Batch size | 1 | 1 |
| Schedule | study rule: up to 200 epochs, plateau halving, early stopping after 10 checks | 500 epochs (OASIS, IXI), 1000 (LPBA40) |
| Training direction | the study's ordered pairs, moving→fixed | `Train.py` (atlas LPBA40) takes an optimizer step on each pair in both directions; the paper's OASIS setting draws two random scans per iteration |

λ = 4 is tied to LNCC, so `brain_intra.sh` (shared λ 2, or MIND under contrast change) and `abdomen_ctmr.sh` (MIND, shared 0.3) keep the shared values.

## Memory

Measured for one training step (LNCC, λ 4, float32, batch 1, peak allocated): OASIS 16.8 GiB, LPBA40/Mindboggle101 11.5 GiB, AbdomenMRCT 14.1 GiB.

## Commands

```bash
# with the launcher (recommended): one model, both checkpoints tested
python run_baselines.py --models TransMatch --root-dir <data> --sim-loss lncc --smooth-weight 4 --dice-weight 0 ...
# directly
bash TransMatch/run_train_TransMatch.sh --root-dir <data> --sim-loss lncc --smooth-weight 4 --dice-weight 0
bash TransMatch/run_test_TransMatch.sh --root-dir <data>
```

Through the recipes: `BL_DETERMINISTIC="TransMatch" bash $RECIPE baselines` (TransMatch is also in the default list).

## Requirements

`requirements-transmatch.txt`: timm, ml_collections (already in the baseline environment).
