# GMF baseline

**Global-aware multi-scale fusion network for unsupervised non-rigid medical image registration**
Q. Zhang, C. Luan, J. Duan, Y. Zhou. Optics and Laser Technology 194:114437, 2026 (doi:10.1016/j.optlastec.2025.114437).

**No official code.** The paper releases no code ("Data will be made available on request"). `network/gmf.py` is our
implementation from the paper's equations (1)–(13) and Figs. 1–3. It is not a vendored upstream file, so there are no
`# PATCH` markers. Choices the paper leaves open are marked `INTERPRETATION` in the code and listed below.

## Model

- **Encoder** (Sec. 3.2, Fig. 2a). It has five levels and is shared by the moving and fixed images. Level 1 runs at
  full resolution; each later level starts with average pooling. Every level computes `T1 = Conv(x)` and
  `T2 = Conv(T1)`, fuses them with TMAF, and applies instance norm and LeakyReLU(0.1).
- **TMAF** (Eqs. 1–4):
  - multi-scale convolutions (3³ + 5³ + 7³, each with ReLU) of T1 and of T2;
  - channel weights: global average and max pooling of both, a 1-D convolution (ECA kernel size), softmax across
    T1/T2;
  - spatial weights: channel average and max of both, a 7³ convolution, softmax across T1/T2;
  - output `(Wc1 + Ws1 + 1)·T1 + (Wc2 + Ws2 + 1)·T2`.
- **Decoder** (Sec. 3.3, Fig. 3). At each level from coarse to fine, a CFD block predicts a residual field from the
  fixed features and the moving features warped by the current field. The CFD block is: Conv, IN-LReLU, Conv, GDLAM,
  IN-LReLU, field head. The residual is fused by Eq. (10), `ϕ_s = ϕ_{s−1}∘φ_s + φ_s`, and the field is upsampled as
  `Up(2ϕ)`.
- **GDLAM** (Eqs. 6–8):
  - channel attention: an MLP C → C/4 → C over the channels of every voxel, then a sigmoid;
  - channel shuffle in 4 groups;
  - spatial attention: 7³ conv → BN → ReLU → 7³ conv → BN → sigmoid.
- **Loss** (Eqs. 11–13): NCC plus λ times the mean squared field gradient; λ = 1 in the paper.

The five levels, the encoder blocks (Conv / AvgPool + 2 Conv, IN, LeakyReLU) and the field fusion of Eq. (10) are
those of ModeTv2's released code, which computes `flow = up(2·(warp(flow, w) + w))`. GMF reuses that skeleton and
replaces ModeTv2's motion-decomposition attention with the CFD/GDLAM decoder and adds TMAF to the encoder.

| Grid | Parameters | Training step, peak (float32, batch 1) | Inference, peak |
|---|---|---|---|
| OASIS 160×224×192 | 28.05 M | 14.0 GiB | 2.8 GiB |
| LPBA40, Mindboggle101 160×192×160 | 28.05 M | 10.3 GiB | 2.2 GiB |
| AbdomenMRCT 192×160×192 | 28.05 M | 12.3 GiB | 2.5 GiB |

The paper reports 8,530 MB training memory at 160×192×160 and no parameter count. Most of our parameters are the 7³
convolutions of TMAF and GDLAM at the deepest levels (128 channels).

## Interpretations (the paper does not specify these)

| Item | Paper | Here |
|---|---|---|
| Channel widths | not given ("similar to VoxelMorph") | ModeTv2's: 8, 16, 32, 64, 128 (`channels=4`) |
| Number of levels | text: five encoder levels and five decoder steps; Fig. 1 draws four feature levels | five, coarsest at 1/16 (grid divisible by 16) |
| T1, T2 of TMAF | "different moments of feature"; Eq. (5) `F_i = TMAF(F_{i-1}, F_i)` | the outputs of the level's first and second convolution |
| Level 1 | Fig. 2a draws one convolution | two convolutions like the other levels (T1, T2 need two) |
| Eq. (5) range | i = 2, 3, 4 | TMAF at every level, as drawn in Fig. 2a |
| Extra pooling (std, min, diagonal) | mentioned in the text, absent from Eqs. (2)–(3) | not used; Eqs. (2)–(3) as written |
| Conv1D kernel k | "dynamic size" | ECA-Net rule `|log2(C)+1|/2`, odd |
| Spatial attention conv of TMAF | "Conv3D" | 7³ |
| Third decoder input "Warp" (Fig. 3) | not explained | not used: Eq. (10) gives CFD(F_i, M_i∘ϕ) |
| "Diff" block before DFF (Fig. 3) | not explained | 3³ convolution to three channels, weights N(0, 10⁻⁵), bias 0 |
| Warping | not given | the framework's trilinear warp, `align_corners=True` (also for features and field composition) |

## Settings

| | Here | Paper (Sec. 4.3) |
|---|---|---|
| Similarity | study LNCC (window 9; 7 on Mindboggle101) on brain, MIND on the abdomen | NCC |
| λ | shared value: 1 on brain (equal to the paper's), 0.3 on the abdomen | 1 |
| Optimizer | Adam, lr 1e-4 (parser default) | Adam, lr 1e-4 |
| Schedule | study rule: up to 200 epochs, plateau halving, early stopping after 10 checks | 30 epochs, polynomial decay (power 0.9) |
| Batch size | 1 | 1 |

No per-model flags are needed: the paper's values equal the study's shared brain values.

## Commands

```bash
python run_baselines.py --models GMF --root-dir <data> --sim-loss lncc --smooth-weight 1 --dice-weight 0 ...
bash GMF/run_train_GMF.sh --root-dir <data> --sim-loss lncc --smooth-weight 1 --dice-weight 0
bash GMF/run_test_GMF.sh --root-dir <data>
```

Through the recipes: `BL_DETERMINISTIC="GMF" bash $RECIPE baselines`. GMF is also in the default lists.

## Requirements

None beyond `requirements-baseline.txt` (PyTorch).
