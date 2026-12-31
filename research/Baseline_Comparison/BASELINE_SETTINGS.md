# Baseline settings and their published sources

What every baseline trains or optimizes with in this study, and how each setting compares with its publication. The commands to run them are in `../task_recipes/README.md`.

Status marks used in the tables:

| Mark | Meaning |
|---|---|
| ✓ | Same as the publication (or the authors' released code where the paper is silent) |
| ≈ | A deliberate study-wide rule, applied identically to every method (Section 1) |
| ⚠ | The paper text and the authors' released code disagree; this study follows the code (Section 4) |
| ? | Not stated in any publication found; the code default is kept |

**Main source.** Almost all learned baselines here are the reimplementations released with TransMorph (Chen et al., *Medical Image Analysis* 2022), and the conventional methods use the settings that paper reports. Its appendix is therefore the primary reference, together with each method's original paper.

---

## 1. Study-wide rules (the same for every learned method, VoteMorph included)

These replace the per-paper training schedules so that every method gets the same budget and the same model-selection rule.

| Setting | This study | TransMorph paper and its baselines | Why |
|---|---|---|---|
| Optimizer | Adam (AMSGrad), lr 1e-4 (CycleMorph 2e-4) | Adam (AMSGrad), lr 1e-4; CycleMorph 2e-4 | ✓ |
| Batch size | 1 | 1 | ✓ |
| Epochs | up to 200, early stopping after 10 validation checks without improvement | 500 fixed | ≈ one budget for all methods |
| LR schedule | halve after 4 checks without improvement (`--scheduler-patience 3`) | polynomial decay, power 0.9 | ≈ |
| Checkpoint | `best.pt` (best validation Dice) | last or best validation Dice | ≈ |
| Augmentation | none | random flips for brain MRI | ≈ (VoteMorph has none either) |
| Brain similarity | squared LNCC, window 9, inside the fixed brain mask | MSE (inter-patient) or squared NCC, window 9 (atlas-to-patient) | ≈ one similarity for all methods; LNCC is the published alternative |
| Brain smoothness λ (diffusion) | 1 (`BL_SMOOTH`) | 1 with NCC/LNCC; 0.02 with MSE | ✓ for the LNCC setting |
| Dice supervision | 0 on the unsupervised track; `DICE_W` (1, 2, …) on the semi-supervised track, each weight in its own folder | weight 1 on OASIS (official OASIS script: NCC + Dice + diffusion, weights 1, 1, 1) | ✓ with `DICE_W=1`; must equal VoteMorph's weight |
| Preprocessing | robust intensity normalization; no prealignment for OASIS/LPBA40/Mindboggle; rigid for the abdomen | min-max to [0, 1]; affinely aligned data | ≈ shared with VoteMorph |
| Abdomen similarity | `SIM_LOSS` (MIND by default), smoothness 0.3 | no published MR-CT setting for these models | a setting of this study, not published |

---

## 2. Learned baselines

Loss column: the brain inter-patient recipe (`brain_inter.sh`). Parameter counts are from building each model on the padded OASIS grid 160×224×192.

| Model | Architecture here | Loss here (brain) | Published | Status | Params |
|---|---|---|---|---|---|
| VxmDense_1 (VoxelMorph-1) | U-Net, encoder 16-32-32-32, decoder 32-32-32-32-8-8 | LNCC + 1·diffusion (+ Dice) | Balakrishnan et al., CVPR 2018, Fig. 3: same channels; NCC n=9 + λ·diffusion | ✓ | 0.26 M |
| VxmDense_2 (VoxelMorph-2) | encoder 16-32-32-32, decoder 32-32-32-32-32-16-16 | same | VoxelMorph TMI 2019, Fig. 3: same; λ≈1 for CC, 0.02 for MSE | ✓ | 0.30 M |
| VxmDensex2, VxmDense_huge | doubled / huge widths from the TransMorph repo | same | TransMorph repo | ✓ | — |
| VoxelMorph-diff | probabilistic diffeomorphic U-Net, 7 integration steps | MSE likelihood, σ = 0.01, prior λ = 10 (KL) | TransMorph paper text: σ = 0.01, λ = 20; official repo model default λ = 10 | ⚠ λ (Section 4) | — |
| CycleMorph | two U-Nets, encoder 16-32-32-32-32, decoder 32-32-32-8-8-3; Adam β1 0.5 | LNCC + 1·diffusion, cycle α = 0.1, identity β = 0.5, lr 2e-4 | CycleMorph (Kim et al., MedIA 2021, preprint): α 0.1, β 0.5, λ 1, lr 2e-4; TransMorph paper: α 0.1, β 0.5, λ 0.02 with MSE / 1 with LNCC | ✓ | — |
| MIDIR | B-spline SVF network, control spacing 3, 7 squaring steps | LNCC + 1·diffusion on the velocity | TransMorph paper text: spacing δ = 2, "same loss and λ as VoxelMorph"; official repo default spacing 3, weights [1, 1] | ⚠ spacing (Section 4) | — |
| ViT-V-Net | patch 8, hidden 252, 12 layers, 12 heads, MLP 3072 | LNCC + 1·diffusion | "default settings from its original work" | ✓ | 31.6 M |
| PVT | embed 20-40-200-320, heads 2-4-8-16, depths 3-10-60-3 | same | TransMorph paper: identical | ✓ | 61.8 M |
| nnFormer | embed 96, depths 2-2-4-2, heads 4-4-8-8, window = grid/32 | same | TransMorph paper: "same Transformer hyperparameters as TransMorph" | ✓ | 45.3 M |
| TransMorph | Swin: embed 96, depths 2-2-4-2, heads 4-4-8-8, window = grid/32 | LNCC + 1·diffusion | TransMorph paper: same; window (5, 6, 7) for 160×192×224 | ✓ | 46.8 M |
| TransMorph-Large / -Small / -Tiny | embed 128 / 48 / 6, official configs | same | TransMorph configs; the official OASIS script uses TransMorph-Large | ✓ | 108.3 / 11.8 / 0.24 M |
| TransMorph_bspl | TransMorph encoder + B-spline SVF, spacing 3 | LNCC + 1·diffusion | paper text: δ = 2; official config cps = (3, 3, 3) | ⚠ spacing (Section 4) | 46.8 M |
| TransMorph_Bayes | TransMorph with MC dropout 0.15; 8 samples averaged at validation/test | LNCC + 1·diffusion | paper: dropout 0.15 | ✓ dropout; ? number of samples | 46.8 M |
| TransMorph_diff | TransMorph encoder, probabilistic diffeomorphic head | MSE likelihood, σ = 0.01, prior λ = 10 | paper text: "same as VoxelMorph-diff" (σ 0.01, λ 20); official config λ = 10 | ⚠ λ (Section 4) | 46.6 M |

The TransMorph ablation variants (No-Conv-Skip, No-Trans-Skip, No-Skip, Lrn, Sin, No-RelPosEmbed) use the official configs and the same rules.

**Window fix (TransMorph family and nnFormer).** The Swin window must tile the deepest feature map, which is the volume divided by 32. The published (5, 6, 7) is 160×192×224 / 32. The prepared data have other axis orders and sizes, so the window is set from the grid at training time and saved in the checkpoint config (`window_rule: padded_shape/32`):

| Dataset | Grid (padded) | Window |
|---|---|---|
| OASIS | 160×224×192 | (5, 7, 6) |
| LPBA40, Mindboggle101 | 160×192×160 | (5, 6, 5) |
| AbdomenMRCT | 192×160×192 | (6, 5, 6) |

### 2.1 UTSRMorph, OTMorph, GroupMorph, and ModeTv2

Each has its own folder with the official network code (`network/`), a `README_<NAME>.md` listing every change to that code, and `UPSTREAM.json` (repository, commit, patches). The training loop, validation, checkpoint selection and testing are the shared framework's, as for every learned baseline. Parameters are counted at the OASIS grid.

| Model | Architecture here | Loss here (brain) | Published / official code | Status | Params |
|---|---|---|---|---|---|
| UTSRMorph | Swin + channel-attention encoder (embed 96, depths 2-2-4-2, heads 4-4-8-8), overlapping attention, super-resolution decoder; window = grid/32 | LNCC + 1·diffusion; Adam amsgrad, lr 1e-4 | Zhang et al., TMI 2024: LNCC window 9 (brain) / MI (MR-CT), λ = 1, lr 1e-4 (OASIS), 2e-4 (abdomen); same architecture (paper Table I) | ✓ (lr 2e-4 on AbdomenMRCT via `--model-lr`) | 89.9 M |
| UTSRMorph-Small / -Large | embed 48 / 128; depths 2-2-2-2 / 2-2-18-2; heads 4-4-4-4 / 4-4-8-16 | same | paper Table I; the official OASIS script trains -Small | ⚠ -Large embed (Section 4) | 20.4 / 269.8 M |
| GroupMorph | 3-level grouping pyramid, groups (4, 2, 2), 8 basic channels, contextual fusion | LNCC + 1·(sum of the per-level smoothness terms); Adam lr 1e-4 | official train.py: NCC + Dice 1 + smooth 1, lr 1e-4, groups (4, 2, 2) | ✓ | 20.4 M |
| ModeTv2 | motion-decomposition Transformer pyramid: 8 first-layer channels, head dim 6, heads 8-4-2-1-1, 3³ neighbourhood | LNCC + 1·diffusion; Adam amsgrad, lr 1e-4 | Wang et al., MedIA 2025: NCC, λ = 1 (LPBA pyramid, Mindboggle), 0.5 (abdomen CT); lr 1e-4; official train.py same network | ✓ brain; ≈ abdomen λ (study rule) | 0.90 M |
| ModeTv2-Large | 32 channels, head dim 12, heads 32-16-8-4-1 | same | paper (large model); no official script | ✓ | 14.4 M |
| ModeTv2-diff, -diff-Large | the same with scaling-and-squaring at each level (official models_cuda_diff.py) | same | paper | ✓ | 0.90 / 14.4 M |
| OTMorph | transport UNet T (base 32) + diffeomorphic registration U-Net G (encoder 16-32-32-32-32, decoder 32-32-32-8-8-3, 7 steps) + critic ResNet_D; G sees [T(moving), fixed], warps the moving image | MSE(T(m), m) − f(T(m)) + 10·(LNCC + 2·diffusion); critic step every 100 iterations; Adam lr 2e-4 | official train.sh: α = 10, λ = 2, OTsteps 100, lr 2e-4; local CC window 9 | ✓ (λ = 2 on every dataset via `--model-smooth-weight`) | 110.1 M (G 0.36, T 12.9, critic 96.8; T + G used at test) |

Notes:
- **Warping convention.** UTSRMorph and GroupMorph normalise sampling coordinates with 2(x/(n−1) − 0.5) but called `grid_sample` with `align_corners=False`, so their own warp was shifted by up to half a voxel from the field. Both now use `align_corners=True`, like every other baseline and the framework's evaluation warp. A test checks that each network's own warp equals the framework's warp of its field.
- **ModeTv2's CUDA operator.** The official code needs a compiled extension (`modet`). Without it the same operator runs in plain PyTorch (`ModeTv2/network/functional.py`), tested against the kernel's indexing. Results are the same; the extension is faster.
- **OTMorph memory.** About 31 GiB (AbdomenMRCT) and 36 GiB (OASIS) during training, including the critic step. Run it on a 40–48 GB GPU.
- **Per-model published values.** The recipes pass `--model-lr UTSRMorph=0.0002` (and -Small/-Large) on AbdomenMRCT, the paper's MR-CT rate, and `--model-smooth-weight OTMorph=2` on every dataset, the official λ (OTMorph's paper text was not available; the training script is its only source). These override the shared values for those models only (`BL_MODEL_FLAGS` in each recipe). ModeTv2's λ (1 brain) equals the shared brain value; its 0.5 was for CT-to-CT, so the abdomen keeps the shared 0.3.
- **Not reproduced (none of the other baselines do these either):** UTSRMorph's random moving/fixed swap, each method's own schedule (polynomial decay, 500 epochs or fixed iterations).

### 2.2 TransMatch

Same layout as §2.1: `TransMatch/network/` holds the official network code, `TransMatch/README_TRANSMATCH.md` lists every change, `UPSTREAM.json` the commit. Checked against the paper (IEEE TMI 43(1), 2024, Sec. III–IV) and the official code.

| Model | Architecture here | Loss here (brain) | Published / official code | Status | Params |
|---|---|---|---|---|---|
| TransMatch | dual-stream Swin encoder (LWSA: patch 4, embed 96, depths 2-2-4-2, heads 4-4-8-8, drop path 0.3, no qkv bias) + local-window cross-attention at 4 levels in both directions (LWCA: 2 blocks, 4 heads) + convolutional decoder; window = grid/32 | LNCC + 4·diffusion (official `gradient_loss`, l2); Adam amsgrad, lr 4e-4 | Chen, Zheng, Gee, TMI 2024: LNCC window 9 with λ = 4 (0.04 with MSE), lr 4e-4, Adam, batch 1, 500 epochs (OASIS); window 5×6×7 for 160×192×224; official `Train.py`: Adam amsgrad, weight decay 0 | ✓ (λ = 4 on inter-subject brain via `--model-smooth-weight`) | 70.8 M used (112.4 M built) |

Notes:
- **Shared encoder.** The released forward pass encodes both images with `moving_lwsa`, and `fixed_lwsa` is never called. The paper says each image has "a separate stream branch" with "feature extraction independently", but not that the weights differ. The released behaviour is kept. The 25.5 M parameters of `fixed_lwsa`, and a further 16.1 M in modules the forward pass never reaches (`c2`, `up4`, one input convolution of each decoder block), are built but receive no gradient. Quote 70.8 M; the profilers count 112.4 M.
- **Warp.** The model returns the displacement, and the adapter warps with the framework's warp (`align_corners=True`). The official STN (not vendored) has the same half-voxel convention mismatch as UTSRMorph and GroupMorph.
- **λ per task.** The paper tuned λ = 4 for LNCC on brain MRI, so only `brain_inter.sh` passes `--model-smooth-weight TransMatch=4`. `brain_intra.sh` and `abdomen_ctmr.sh` keep their shared values, as for ModeTv2.
- **Not reproduced:** the official `Train.py` takes an optimizer step on each atlas pair in both directions (LPBA40). The study trains on its ordered pairs, as for every method.
- **Memory** (one training step, float32): OASIS 16.8 GiB, LPBA40/Mindboggle101 11.5 GiB, AbdomenMRCT 14.1 GiB.

### 2.3 GMF (implemented from the paper)

GMF has **no official code** ("Data will be made available on request"). `GMF/network/gmf.py` is written from the paper (Optics and Laser Technology 194:114437, 2026, Sec. 3–4, Eqs. 1–13, Figs. 1–3). `GMF/README_GMF.md` lists every choice the paper leaves open, and `UPSTREAM.json` records that there is no upstream.

| Model | Architecture here | Loss here (brain) | Published | Status | Params |
|---|---|---|---|---|---|
| GMF | shared 5-level encoder (Conv / AvgPool + 2 Conv, IN, LeakyReLU; widths 8–128) with TMAF after each level (3³/5³/7³ multi-scale convs, channel + spatial attention, softmax fusion of the level's two conv outputs) + coarse-to-fine decoder (CFD: Conv, IN-LReLU, Conv, GDLAM, IN-LReLU, field head) with field fusion ϕ_s = ϕ_{s−1}∘φ_s + φ_s and Up(2ϕ) | LNCC + 1·diffusion (mean squared gradient); Adam, lr 1e-4 | Zhang, Luan, Duan, Zhou, OLT 2026: NCC + λ‖∇ϕ‖², λ = 1, Adam, lr 1e-4, batch 1, 30 epochs with polynomial decay | implemented from the paper; paper values = shared values | 28.05 M |

Notes:
- **Interpretations.** The paper does not give the channel widths, what T1 and T2 of TMAF are, the field head, or how the fourth decoder input ("Warp", Fig. 3) is used. The five levels, the encoder blocks and the fusion of Eq. (10) match ModeTv2's released code exactly, so ModeTv2's widths (2c … 32c, c = 4) are used. T1 and T2 are the outputs of a level's two convolutions. See `README_GMF.md` for the full list.
- **No per-model flags.** The paper's λ = 1 with NCC and lr 1e-4 equal the shared brain values. On the abdomen GMF uses the shared MIND weight 0.3.
- **Not reproduced:** the 30-epoch polynomial schedule is replaced by the study-wide schedule, as for every method.
- **Memory** (one training step, float32): OASIS 14.0 GiB, LPBA40/Mindboggle101 10.3 GiB, AbdomenMRCT 12.3 GiB. The paper reports 8,530 MB at 160×192×160 and no parameter count. Most of our 28 M parameters are the 7³ convolutions of TMAF and GDLAM at the deepest levels.
- **The paper's own baseline tables** (PR++, DMR, PCnet, PIViT, ModeTv2 rows) repeat ModeTv2's published numbers; they were not used to check anything here.

---

## 3. Conventional baselines

The code defaults are the TransMorph paper's **brain** settings, used by `brain_inter.sh` and the single-modality branch of `brain_intra.sh`. `abdomen_ctmr.sh` passes the paper's **XCAT-to-CT** (abdomen) schedules, with multi-modal similarities because the pairs are CT→MR.

### 3.1 Brain (OASIS, LPBA40, Mindboggle101)

| Method | Settings here (code defaults) | Published (TransMorph paper, brain) | Status |
|---|---|---|---|
| SyN (ANTs) | MSQ; Gaussian smoothing (update field) 3, total 0; 3 levels × 180, 80, 40 iterations; step 0.2 | MSQ, smoothing 3, three scales of 180, 80, 40 | ✓; ? step (not reported, ANTsPy default) |
| NiftyReg (reg_f3d) | SSD; bending energy 0.0002; 3 levels × 300 iterations; control-point spacing 5 voxels (reg_f3d default) | SSD, bending 0.0002, three scales × 300 | ✓ |
| LDDMM (torch_lddmm) | MSE on images scaled to 0–255 (`--intensity-scale 255`); kernel a = 5, power p = 2, matching σ = 4, regularization σR = 10, 500 iterations; gradient step 0.005, 5 time steps | kernel size 5, power 2, matching coefficient 4, regularization coefficient 10, 500 iterations | ✓; ? step and time steps; intensity scale 255: with images in [0, 1] the gradient step is too small to move the field |
| deedsBCV | SSC; grid 6×5×4×3×2, search radius 6×5×4×3×2, quantization 5×4×3×2×1; regularization α 1.6 | SSC; grid 6×5×4×3×2, radius 6×5×4×3×2, quantization 5×4×3×2×1 | ✓; ? α (deeds default) |

### 3.2 AbdomenMRCT (CT → MR)

| Method | Settings here (`abdomen_ctmr.sh`) | Published (TransMorph paper, XCAT-to-CT, single modality) | Status |
|---|---|---|---|
| SyN | **Mattes MI**; smoothing 5; 160, 100, 40 iterations | CC; smoothing 5; 160, 100, 40 | schedule ✓; metric changed for MR-CT |
| NiftyReg | **NMI** (reg_f3d's default similarity); bending 0.0005; 5 levels × 500 iterations | SSD; bending 0.0005; five scales × 500 | schedule ✓; similarity changed for MR-CT |
| deedsBCV | SSC; grid 8×7×6×5×4, radius 8×7×6×5×4, quantization 5×4×3×2×1 | same | ✓ (SSC is modality-independent) |
| LDDMM | not run (its MSE matching term is invalid across modalities) | — | — |

#### 3.2.1 Not run on AbdomenMRCT: LDDMM, VoxelMorph-diff, TransMorph_diff

Three baselines are not run on AbdomenMRCT (CT → MR). `abdomen_ctmr.sh` leaves them out of its default lists: `BL_CONVENTIONAL` has no LDDMM, and `BL_PROBABILISTIC` is empty. All three run on the brain datasets and on AbdomenCTCT (CT → CT).

| Method | Why not on AbdomenMRCT |
|---|---|
| **LDDMM** (torch_lddmm) | Its only matching term is the sum of squared intensity differences (`calculateMatchingEnergyMSE`); the library has no mutual-information or modality-independent option. Between CT and MR the same tissue has unrelated intensities: bone is bright in CT and dark in MR, while air and cortical bone are both dark in MR. Minimising squared differences therefore pulls structures towards places of similar brightness, not towards the same anatomy. The library's contrast correction (`cc`) fits one global polynomial from moving to fixed intensities, which cannot represent a CT-to-MR mapping that is not a function of intensity. The published settings (σ = 4 in 8-bit units) are also calibrated for same-contrast MSE. |
| **VoxelMorph-diff** | Its published objective is a Gaussian likelihood on intensity differences (MSE with σ = 0.01) plus a KL prior. The MSE term fails across modalities for the same reason as LDDMM. Swapping in MIND would change the model's objective: the balance between likelihood and prior (`PROB_SIM_WEIGHT`, default 1000) has never been calibrated for MIND, so the result would be neither the published method nor a tuned one. |
| **TransMorph_diff** | The same probabilistic objective as VoxelMorph-diff (MSE likelihood + KL prior), for the same reasons. |

The other conventional methods have a multi-modal form, so they stay in. SyN uses Mattes mutual information, NiftyReg uses NMI, and deedsBCV uses its self-similarity context (SSC) features, which are modality-independent. The deterministic learned baselines are trained with MIND, as VoteMorph is.

This is a default, not a block: `BL_CONVENTIONAL="... LDDMM"` or `BL_PROBABILISTIC="VoxelMorph-diff TransMorph_diff"` still runs them, but those results would not be a valid or published configuration.

`brain_intra.sh` with `CONTRAST_CHANGE=1` uses the brain schedules with Mattes MI for SyN and NMI for NiftyReg.

## 4. Where the paper and the released code disagree

| Model | Paper text | Released code (used here) | To use the paper value |
|---|---|---|---|
| VoxelMorph-diff | λ = 20 | `prior_lambda = 10` (model default) | `BL_EXTRA="--prior-lambda 20 --prior-lambda-mean 20"` |
| TransMorph_diff | λ = 20 ("same as VoxelMorph-diff") | `prior_lambda = 10`, `prior_lambda_mean = 10` (official config) | same flags |
| MIDIR | control spacing δ = 2 | `cps = (3, 3, 3)` (model default; the official training script does not override it) | `BL_EXTRA="--control-spacing 2 2 2"` |
| TransMorph_bspl | δ = 2 | `cps = (3, 3, 3)` (official config) | same flag |
| UTSRMorph-Large | embed 128 (Table I) | embed 160 in models_oasis, 128 in models_abdomen | — (128 is used: the paper and one of the two released configs agree) |

The released code is what produced the published numbers, so it is the default here. Report it as "the authors' released configuration". Pass `BL_EXTRA` only to a run of that one model, because the flags do not exist for the others.

---

## 5. Not verified, or no published value

- **SyN step size, LDDMM step size and time steps, deeds regularization α.** Not reported; library defaults kept (0.2, 0.005 and 5, 1.6).
- **TransMorph-Bayes number of dropout samples at test time.** 8 here; not checked against the paper.
- **CycleMorph smoothness λ.** The arXiv preprint gives λ = 1 for brain; the TransMorph paper uses 0.02 with MSE and 1 with LNCC. With LNCC both give 1, which is what is used. The MedIA version was not checked.
- **ViT-V-Net.** "Default settings" per the TransMorph paper; the configs are the released ones and were not re-derived from the original papers.
- **MIDIR.** Checked against the TransMorph paper and repository only.
- **GroupMorph and OTMorph.** Their settings come from the official training scripts. UTSRMorph and ModeTv2 were checked against their arXiv versions (2410.20348, 2403.16526 v2). TransMatch was checked against the published IEEE TMI version.
- **GMF.** No official code; implemented from the published paper. Its architecture could not be checked against code, and its parameter count is not published (§2.3).
- **ModeTv2 paper's learning-rate schedule and epochs** (polynomial decay, 30 epochs for pyramid models) are replaced by the study-wide schedule, as for every method.


---

## Sources

- Chen et al., TransMorph: Transformer for unsupervised medical image registration, *MedIA* 2022 — [arXiv 2111.10480 v6](https://arxiv.org/html/2111.10480v6), appendix "Baselines" and "TransMorph" settings.
- Official TransMorph repository — [OASIS training script](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/OASIS/TransMorph/train_TransMorph.py) (NCC + Dice + diffusion, weights 1, 1, 1; 500 epochs; polynomial decay; TransMorph-Large), [TransMorph-diff config](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/TransMorph/models/configs_TransMorph_diff.py), [TransMorph-bspl config](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/TransMorph/models/configs_TransMorph_bspl.py), [IXI MIDIR](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/IXI/Baseline_registration_methods/MIDIR/train_MIDIR.py) and [VoxelMorph-diff](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/IXI/Baseline_registration_methods/VoxelMorph-diff/train_vxm_diff.py) training scripts.
- Balakrishnan et al., An unsupervised learning model for deformable medical image registration, CVPR 2018 — [arXiv 1802.02604](https://arxiv.org/abs/1802.02604), Fig. 3 (VoxelMorph-1 and -2).
- Balakrishnan et al., VoxelMorph, *IEEE TMI* 2019 — [arXiv 1809.05231](https://arxiv.org/abs/1809.05231): NCC n = 9, Adam 1e-4, batch 1, λ ≈ 1 (CC) / 0.02 (MSE).
- Dalca et al., Unsupervised learning of probabilistic diffeomorphic registration, *MedIA* 2019 — [arXiv 1903.03545](https://arxiv.org/abs/1903.03545).
- Kim et al., CycleMorph, *MedIA* 2021 — [arXiv 2008.05772](https://arxiv.org/abs/2008.05772).
- Qiu et al., Learning diffeomorphic and modality-invariant registration using B-splines (MIDIR), MIDL 2021 — [PMLR v143](https://proceedings.mlr.press/v143/qiu21a.html).
- Zhang et al., UTSRMorph, *IEEE TMI* 2024 — [IEEE 10693635](https://ieeexplore.ieee.org/document/10693635), [arXiv 2410.20348](https://arxiv.org/abs/2410.20348); code [Runshi-Zhang/UTSRMorph](https://github.com/Runshi-Zhang/UTSRMorph) at `7c9508d`.
- Kim, Zhuang, Mathai, Summers, OTMorph, *IEEE TMI* 2024 — [IEEE 10621700](https://ieeexplore.ieee.org/document/10621700); code [boahK/OTMorph](https://github.com/boahK/OTMorph) at `5e22b2b`.
- GroupMorph, *IEEE TMI* 2024 — [IEEE 10530124](https://ieeexplore.ieee.org/document/10530124); code [TVayne/GroupMorph](https://github.com/TVayne/GroupMorph) at `44b2406`.
- Chen, Zheng, Gee, TransMatch, *IEEE TMI* 43(1):15–27, 2024 — [IEEE 10158729](https://ieeexplore.ieee.org/document/10158729), doi 10.1109/TMI.2023.3288136; code [tzayuan/TransMatch_TMI](https://github.com/tzayuan/TransMatch_TMI) at `cb30a9c`.
- Zhang, Luan, Duan, Zhou, Global-aware multi-scale fusion network for unsupervised non-rigid medical image registration (GMF), *Optics and Laser Technology* 194:114437, 2026 — doi 10.1016/j.optlastec.2025.114437; no code released.
- Wang, Wang, Ni, Wang, ModeTv2, *MedIA* 2025 — [doi 10.1016/j.media.2025.103862](https://doi.org/10.1016/j.media.2025.103862), [arXiv 2403.16526](https://arxiv.org/abs/2403.16526); code [ZAX130/ModeTv2](https://github.com/ZAX130/ModeTv2) at `aa91fa1`.
