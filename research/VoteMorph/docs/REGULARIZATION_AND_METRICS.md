# Regularization terms and deformation metrics

This file explains every term of the VoteMorph training loss: what it is, its exact equation as the code computes it, and what it is for. It then explains every quality measure used in validation, testing and the sweep tables. These include fold %, nonpositive Jacobian, folded cells, SDlogJ, and the "brain" and whole-grid versions.

The equations follow the code. The losses are in `model/losses.py`, the derivatives and Jacobians in `model/utils.py`, the cell geometry in `cell_geometry.py`, and the metrics in `evaluation_metrics.py`.

---

## 1. Notation and what the network outputs

**Images and the field.**
- $F$ is the fixed image and $M$ the moving image.
- For every voxel $x$ of the fixed grid, the network predicts a displacement $u(x) \in \mathbb{R}^3$ in **voxel units**.
- The warped image is $M(\varphi(x))$, with $\varphi(x) = x + u(x)$ ("pull" convention).
- So **all fields live on the fixed grid**, and every mask used below is the fixed image's mask.

**The Jacobian matrix.** The local linear map of $\varphi$ is

$$\nabla\varphi(x) = I + \nabla u(x), \qquad J(x) = \det\big(I + \nabla u(x)\big).$$

$J(x)$ is the **local volume change**:

| Value | Meaning |
|---|---|
| $J = 1$ | volume kept |
| $J = 2$ | doubled |
| $J = 0.5$ | halved |
| $J \le 0$ | the map has **folded**: space is turned inside out, two points land on the same place, and the transform has no valid inverse there |

Anatomy never folds, so a folded field is physically wrong even if Dice is high.

**Derivatives.** $\partial_a$ is the derivative along axis $a \in \{x,y,z\}$. The code uses `torch.gradient`: central differences $\tfrac12\,[u(i{+}1) - u(i{-}1)]$ inside, and one-sided differences at the borders. Units are voxels.

**Stages and fields.** A model has 1, 2 or 3 stages:

| Model | Stages (node stride) |
|---|---|
| `votemorph_svf` / `_disp` | fine (4) |
| `coarsetofine` | coarse (8) → fine (4) |
| `coarsetofinest` | coarse (8) → fine (4) → finer (2) |

Each stage $s$ predicts its own field $w_s$:
- **SVF models:** $w_s = v_s$ is a *stationary velocity field*. It is turned into a displacement by *scaling and squaring*:
  - start from $v_s / 2^7$;
  - compose it with itself 7 times, so $\exp(v_s) = (\mathrm{id} + v_s/2^7)^{\circ 2^7}$.

  In the continuous limit this always gives a smooth, invertible map. On a voxel grid it can still fold when $v_s$ is rough.
- **Displacement models:** $w_s$ is the stage's displacement directly.

The stages are composed one after the other: $\varphi = \varphi_3 \circ \varphi_2 \circ \varphi_1$. The cumulative field after stage $s$ is called `stage_displacements[s]` in the code. The last one is the output $u$.

Which field each term acts on matters:

| Term | Acts on |
|---|---|
| diffusion, bending | the **per-stage** field $w_s$ (the velocity for SVF models), averaged over stages |
| Jacobian, cell Jacobian | the **cumulative** displacement after each stage (`--jac-loss all`, default) or only the final one (`final`) |
| Dice | the cumulative displacement of the selected stage(s) |
| inverse consistency | the final displacement |

**The total loss** is a weighted sum:

$$\mathcal{L} = \lambda_{sim}\,\mathcal{L}_{sim} + \lambda_{aux}\,\mathcal{L}_{aux} + \lambda_{diff}\,\mathcal{R}_{diff} + \lambda_{bend}\,\mathcal{R}_{bend} + \lambda_{jac}\,\mathcal{R}_{jac} + \lambda_{cell}\,\mathcal{R}_{cell} + \lambda_{cap}\,\mathcal{R}_{cap} + \lambda_{dice}\,\mathcal{L}_{dice} + \lambda_{inv}\,\mathcal{R}_{inv}$$

Each $\lambda$ is a flag `--lam-<name>`. A weight of 0 switches the term off and costs nothing.

---

## 2. The data terms (what pulls the images together)

They are not regularizers, but you need them to understand the trade-off. Every regularizer competes with them.

### 2.1 Image similarity `--lam-sim`, `--sim-loss`

**LNCC (brain default, `--lncc-window 9`).** Local normalized cross-correlation over a $9^3$ window $W(x)$. With local means $\bar M, \bar F$ over the window:

$$\mathrm{CC}(x) = \frac{\big(\sum_{W(x)}(M_\varphi-\bar M)(F-\bar F)\big)^2}{\sum_{W(x)}(M_\varphi-\bar M)^2\;\sum_{W(x)}(F-\bar F)^2 + \epsilon}, \qquad \mathcal{L}_{sim} = -\operatorname{mean}_{x\in\Omega_F}\mathrm{CC}(x)$$

- It is the *squared* correlation, so it lies in $[0, 1]$ and the loss lies in $[-1, 0]$. The history columns show values like −0.41 to −0.80.
- It is insensitive to local brightness and contrast, which suits MR.
- With `--mask-similarity` (default on), it is averaged only inside the fixed mask $\Omega_F$. Outside the mask the field gets **no** image force at all, only the regularizers.

**Other choices:** MSE, `hybrid` (LNCC + MSE), and the multi-modal ones (`mind`, `mi`, `nmi`, `ccre`, `ngf`). AbdomenMRCT uses MIND with weight 3, because CT and MR intensities are not comparable.

### 2.2 Auxiliary stage similarity `--lam-aux-sim` (default 0)

The same similarity at half resolution, applied to every intermediate stage of a multi-stage model, so that the early stages are also pulled toward a good alignment.

### 2.3 Dice loss `--lam-dice`, `--dice-loss`

This is the semi-supervised term, and it needs labels:
- The moving labels are one-hot encoded and warped (trilinear), giving $\hat m_l$.
- They are compared with the fixed labels $f_l$:

$$\mathcal{L}_{dice} = 1 - \frac{1}{|L|}\sum_{l \in L}\frac{2\sum_x \hat m_l f_l}{\sum_x \hat m_l + \sum_x f_l}$$

- $L$ is the set of foreground labels present in the pair.
- `final` applies it to the last stage only.
- `hybrid` applies it to every stage, with weights coarse 0.6, fine 1, finer 1.
- Recipes use weight 0 (unsupervised track) or `DICE_W` (semi-supervised track).

The Dice loss pulls structure boundaries into place even where intensities are ambiguous. It can also roughen the field, because it rewards matching label edges at any cost. The regularizers have to balance it.

---

## 3. The smoothness regularizers

### 3.1 Diffusion `--lam-diff`

**What it is.** The squared first derivatives of the field (the "membrane" or gradient energy):

$$\mathcal{R}_{diff}(w) = \frac{1}{3}\sum_{a\in\{x,y,z\}} \operatorname{mean}_{x,\,c}\big(\partial_a w_c(x)\big)^2 = \frac{1}{9}\,\operatorname{mean}_x \lVert \nabla w(x)\rVert_F^2$$

- The mean runs over voxels, the 3 components $c$ and the batch.
- For multi-stage models the value is averaged over stages: $\frac{1}{S}\sum_s \mathcal{R}_{diff}(w_s)$.
- This is the same scale as VoxelMorph's `Grad('l2')` loss, which is why VoxelMorph's weight (≈1 with NCC) is a meaningful reference point.

**What it does.**
- It penalizes **any** change of the field between neighbouring voxels: shearing, stretching, rotating and compressing alike.
- Only a constant translation costs nothing.
- Its effect is like heat diffusion: it spreads a local displacement out over a neighbourhood.

**Benefits.**
- It removes the noisy, voxel-scale "jitter" a network otherwise produces to over-fit the similarity. This jitter makes the warped images look grainy at borders and raises SDlogJ and folding.
- It is the most effective single knob against folding: in the OASIS sweep, every increase cut folds and SDlogJ.
- Without labels it also *raised* Dice (0.68 at weight 0.01 → 0.72 at weight 1–10). A rough field fits LNCC with local intensity tricks instead of moving the anatomy.

**Costs.**
- Too strong, and the field cannot make large or sharp local deformations, so Dice drops.
- It penalizes uniform stretching too, so it slightly biases toward too little volume change.

**Importance: the main regularizer.**

### 3.2 Bending energy `--lam-bend`

**What it is.** The squared second derivatives (thin-plate energy):

$$\mathcal{R}_{bend}(w) = \sum_{a}\operatorname{mean}_{x,c}\big(\partial_a^2 w_c\big)^2 + 2\sum_{a<b}\operatorname{mean}_{x,c}\big(\partial_a\partial_b w_c\big)^2$$

Here $\partial_a^2$ is computed as two successive central differences.

**What it does.**
- It penalizes **curvature** of the field, not its slope.
- Any *affine* field (translation, rotation, uniform scaling, shear) has zero second derivatives, so it is free.
- It prefers fields that bend gently, like a thin metal plate.

**Benefits.**
- It allows large, smoothly varying deformations (e.g. a global size difference between two brains) without penalty.
- It still suppresses wiggles.

**Costs.**
- Smooth local stretching or compression stays free, so the spread of volume change (SDlogJ) stays higher than with diffusion.
- In the sweep, `b1` had a Dice close to `d1` (0.715 vs 0.719) but was rougher (SDlogJ 0.59 vs 0.56).

**Importance: secondary.** It is kept at 0.01 as a small curvature prior. Diffusion does the main work.

### 3.3 Physical units `--physical-regularization` (default off)

This computes both energies on the field converted to millimetres, with derivatives taken along physical axes using the image affine. It matters when voxels are anisotropic, e.g. 1 × 1 × 3 mm. All prepared datasets are near-isotropic, so it is off.

---

## 4. The folding penalties

These do not make the field smooth in general. They act **only where the field is close to folding**, so they are usually small and switch on locally.

### 4.1 Voxel Jacobian penalty `--lam-jac`, `--jac-margin`

**What it is.** A one-sided (hinge) penalty on the determinant from central differences:

$$\mathcal{R}_{jac}(u) = \operatorname{mean}_x\Big[\max\big(0,\;\varepsilon - J(x)\big)\Big]^2, \qquad J = \det(I + \nabla u)$$

- $\varepsilon$ is `--jac-margin`, default 0, and 0.05 in presets E26–E30.
- It is applied to every cumulative stage displacement (`--jac-loss all`, averaged) or only the final one (`final`).

**What it does.**
- Wherever $J$ falls below $\varepsilon$, the penalty grows quadratically and pushes the network to *un-fold* that spot.
- It is exactly zero wherever $J > \varepsilon$, so it does not restrict normal deformation at all.
- With $\varepsilon = 0$ it only reacts once a voxel has *already* folded. A positive margin keeps $J$ clear of zero, which leaves a safety gap.

**Benefits.**
- It targets exactly the defect the "% nonpositive Jacobian" metric counts.
- It costs no Dice where there is no folding.

**Limits.**
- Central differences skip the voxel itself: $\partial_x u(i)$ uses $u(i{+}1)$ and $u(i{-}1)$, not $u(i)$. So an alternating pattern can be invisible to it. For example, $u_x(i) = 0.6\,(-1)^i$ has central derivative 0 everywhere, so $J = 1$ everywhere, but neighbouring voxels cross over each other. See §4.2.
- Its value in the logs is tiny ($10^{-7}$–$10^{-4}$), because only a few voxels are active. That is expected.

**Importance: a guard rail.** It is on by default (0.02 for brain, 0.05 for intra-subject and the abdomen). On its own it cannot fix a rough field: our sweep runs had it on and still folded at low diffusion.

### 4.2 Cell-folding penalty `--lam-cell-jac` (the "cell Jacobian")

**The idea.** Think of the voxel centres as the corners of small cubes ("cells"). There are $(N_x{-}1)(N_y{-}1)(N_z{-}1)$ cells. Each cube is split into **6 tetrahedra** (the Kuhn triangulation in `cell_geometry.py`). Each tetrahedron runs from corner $(0,0,0)$ to $(1,1,1)$ along one of the 6 orders of stepping in $x$, $y$, $z$.

For a tetrahedron with corners $p_0, p_1, p_2, p_3$, the warped corners are $\varphi(p_k) = p_k + u(p_k)$. Its signed volume, times 6, is

$$D = \sigma\,\det\big[\varphi(p_1)-\varphi(p_0),\;\varphi(p_2)-\varphi(p_0),\;\varphi(p_3)-\varphi(p_0)\big]$$

- $\sigma = \pm1$ fixes the orientation, so that $D = 1$ for the identity map.
- $D \le 0$ means that tetrahedron has been flipped or crushed.

**The penalty** is the same hinge as §4.1, averaged over the 6 tetrahedra of every cell:

$$\mathcal{R}_{cell}(u) = \frac{1}{6}\sum_{t=1}^{6}\operatorname{mean}_{\text{cells}}\Big[\max\big(0,\;\varepsilon - D_t\big)\Big]^2$$

**Why it is stricter than §4.1.** It uses the displacements at **adjacent** voxels directly, with no averaging over two spacings.
- Interpolate the field linearly inside each tetrahedron (the simplest interpolation of the discrete field). If all 6 tetrahedra of all cells have $D > 0$, no piece of that interpolated map turns inside out.
- The checkerboard example of §4.1 is caught: neighbours 1 voxel apart move by $1 - 2(0.6) = -0.2$ relative to each other, so $D < 0$.

It is still a local check. It does not prove global invertibility; for example, two far-apart regions could still overlap.

**Benefits.**
- It removes the sub-voxel folds that the voxel Jacobian misses.
- These appear mostly in:
  - the stride-2 "finer" stage of coarse-to-finest;
  - displacement models;
  - fields made by many compositions.

  The coarse-to-finest sweep runs show exactly this: whole-grid nonpositive Jacobian only 0.002–0.02%, but 1.5–4% folded brain cells.

**Costs.**
- About 6 determinant evaluations per voxel, which means somewhat more memory and time.
- It is **off by default** (`0.0`); presets E27–E30 use 0.01 with margin 0.05.

**Importance.**
- It is the right tool if diffusion alone cannot bring the folded-cell fraction under 1% without losing Dice.
- That is the fallback named in round 4 of the sweep.

---

## 5. The capacity penalty `--lam-cap` (VoteMorph-specific)

**Background.** VoteMorph computes each fixed node's displacement by **attention** over $k$ candidate moving nodes:
- fixed node $i$ gives weights $a_{ij} \ge 0$ with $\sum_j a_{ij} = 1$ (averaged over heads) to moving nodes $j$;
- its target is roughly the weighted mean of those nodes' positions.

**What it is.** The total attention "mass" each moving node receives is

$$m_j = \sum_i s_i\, a_{ij},$$

where $s_i$ is 1 for fixed nodes inside the support mask and 0 otherwise. The penalty punishes moving nodes that are **over-used**:

$$\mathcal{R}_{cap} = \operatorname{mean}_j\Big[\max\big(0,\; m_j - 1\big)\Big]^2$$

- It is averaged over stages.
- When the keys are a sampled subset (dense-key modes), $m_j$ is first divided by its expected value, total support mass / number of keys.
- It is computed in training only.

**What it does.**
- In a correct one-to-one correspondence, every moving node is matched about once ($m_j \approx 1$).
- If many fixed nodes all attend to the *same* moving node, they will all be mapped to the same place. That is a collapse: a region shrinks to a point, $J \to 0$, and folds appear around it.
- The penalty discourages such many-to-one matching. It acts like a soft "each moving point has capacity 1" constraint, similar to a mass-conservation or optimal-transport marginal.
- It is one-sided: under-used nodes ($m_j < 1$) are not penalized, since tissue can legitimately be compressed or absent.

**Benefits.**
- It keeps the attention spread out and the matching closer to a bijection. That indirectly prevents contraction folds and degenerate solutions (e.g. everything matched to a bright edge).
- It acts on the **matching** itself, before any field exists, so it complements the field regularizers. They act after the field is formed.

**Importance: small but always on** (0.005). It shapes how matches are formed; it is not the main smoothness control.

---

## 6. Inverse consistency `--lam-inverse`, `--inverse-mode` (default 0)

**What it is.** The model registers $M \to F$ and also $F \to M$, giving forward and reverse fields $u_{ab}$ and $u_{ba}$. Composing them should give the identity:

$$r(x) = u_{ab}(x) + u_{ba}\big(x + u_{ab}(x)\big) \approx 0,$$

$$\mathcal{R}_{inv} = \tfrac12\big(\operatorname{mean}_{\text{valid}}\lVert r_{ab}\rVert^2 + \operatorname{mean}_{\text{valid}}\lVert r_{ba}\rVert^2\big)$$

- "Valid" means the points that land inside the image, after cropping a border of 2 voxels.
- `--inverse-mode gradient` penalizes the derivatives of $r$ instead, so a constant offset is allowed.

**Benefits.**
- The two directions agree, which makes the result symmetric: registering A→B or B→A gives consistent anatomy.
- A field with an approximate inverse cannot fold much.
- It is most useful for same-subject (longitudinal) registration, where the result should be invertible.

**Costs.**
- Two forward passes, so roughly **double the memory and time**.
- It is used in `brain_intra.sh` (0.01) and presets E09, E10, E13–E15 and E25. It is off for the main inter-subject comparison.

---

## 7. Which terms matter and how much

The current recipe values, and how much each term actually contributes in practice:

| Term | Flag | brain_inter | brain_intra | abdomen | Role | Importance |
|---|---|---|---|---|---|---|
| similarity | `--lam-sim` | LNCC 9, 1 | LNCC 9, 1 (MIND, 3 with `CONTRAST_CHANGE=1`) | MIND, 3 | pulls images together | essential |
| Dice | `--lam-dice` | 0 / `DICE_W` | 0 (opt. 0.5) | `DICE_W` | pulls labels together | semi-supervised track only |
| diffusion | `--lam-diff` | 0.01 → **to be raised** (sweep: 10 for svf, ≥3 for c2f) | 0.03 | 0.01 | global smoothness | **the main regularizer** |
| bending | `--lam-bend` | 0.01 | 0.03 | 0.01 | curvature | secondary |
| voxel Jacobian | `--lam-jac` | 0.02 | 0.05 | 0.05 | folds (central differences) | guard rail |
| cell Jacobian | `--lam-cell-jac` | 0 | 0 | 0 | sub-voxel folds | targeted fix (E27–E30) |
| margin | `--jac-margin` | 0 | 0 | 0 | safety gap for both Jacobian hinges | ablation (E26–E30) |
| capacity | `--lam-cap` | 0.005 | 0.005 | 0.005 | one-to-one matching | small, always on |
| inverse | `--lam-inverse` | 0 | 0.01 | 0 | symmetry, invertibility | intra-subject |

How to read the logged losses: the trainer prints each **unweighted** term. Two OASIS examples at epoch 40:

| Run | similarity | diffusion × weight | Jacobian × weight |
|---|---|---|---|
| `votemorph_svf` d10 | −0.41 | 0.0068 × 10 = 0.068 | 0 |
| coarse-to-finest d3 | −0.79 | 0.0166 × 3 = 0.05 | ≈ 1e-7 |

- The weighted diffusion term is about 5–15% of the similarity term.
- The Jacobian term is tiny because it only fires on the few near-folded voxels.
- A larger smoothness weight makes the network *choose* smoother fields. The unweighted diffusion value goes down: 0.0217 at d3 vs 0.0068 at d10 for `votemorph_svf`.

Rules of thumb:
1. **Fix smoothness with diffusion first.** It improves every measure until Dice starts to fall.
2. **Use the Jacobian terms for the folds that remain,** not to replace smoothing.
3. **Use the cell penalty when the metrics disagree:** a low voxel fold % but a high folded-cell %. That is the coarse-to-finest situation.
4. **Do not add bending on top of strong diffusion** unless curvature artefacts are visible.

---

## 8. Evaluation measures

All measures are computed on the **final composite field**. It includes the rigid prealignment when one is used, on the fixed grid in voxel units. A rigid transform has $J = 1$ everywhere, so it changes no folding number. The same functions score VoteMorph and every baseline.

### 8.1 Where: "brain" vs whole grid

**Whole grid** means every voxel of the fixed image volume: the head plus the empty background around it. For OASIS that is 160 × 224 × 192 ≈ 6.9 M voxels.

**Brain ($\Omega_F$)** means the voxels inside the **fixed image's mask** from the dataset's `masks*/` folder:
- brain datasets: the brain mask (the region left after skull stripping), about 1.9–2.1 M voxels on OASIS, i.e. 28–31% of the grid;
- AbdomenMRCT: the dataset's ROI mask. There, "brain" in a column name simply means "inside the fixed mask".

It is the fixed mask because the field is defined on the fixed grid: $u(x)$ says where fixed voxel $x$ looks in the moving image.

Why both versions exist:
- **Outside the brain** there is no image content. With masked similarity, the field there is shaped only by the regularizers and by how the network extrapolates. Folds there do not damage anatomy, but they still count in whole-grid numbers.
- **Inside the brain** is what matters anatomically. Whole-grid fractions *dilute* brain problems with millions of easy background voxels. For example, coarse-to-finest `d3` has a whole-grid nonpositive Jacobian of only 0.002%, yet 1.5% of the cells touching the brain are folded.
- Papers usually report whole-grid numbers, so both are kept: whole-grid for comparison with the literature, brain for honest anatomy.

### 8.2 Nonpositive Jacobian (`nonpositive_jacobian`, the "fold %")

$$\text{fold} = \frac{\#\{x : J(x) \le 0\}}{\#\{x\}}$$

- $J$ is the central-difference determinant of §1.
- It is stored as a fraction (0.005 = 0.5%); sweep tables show it in % as **fold %**.

| Key | Meaning |
|---|---|
| `nonpositive_jacobian` | whole grid; the number VoxelMorph and TransMorph papers report as "% of $|J| \le 0$" |
| `negative_jacobian` | strictly $J < 0$ |
| `nonpositive_jacobian_brain` | the same count inside the brain mask |
| `jacobian_min`, `jacobian_mean` | the most compressed or folded voxel; the average volume change (≈ 1 for a volume-preserving registration) |

It is the folding measure that registration papers report.

### 8.3 Folded cells (`cell_fold_fraction`, "cellB" for the brain version)

Using the 6-tetrahedron construction of §4.2 (as a metric now, not a loss):

| Key | Meaning |
|---|---|
| `cell_fold_fraction` | fraction of all cells (voxel cubes) in which **at least one** of the 6 tetrahedra has $D \le 0$ |
| `cell_fold_fraction_brain` (**cellB**) | the same fraction over the cells that touch the brain: at least one of their 8 corners is inside the mask |
| `tetrahedron_nonpositive_fraction` | fraction of individual tetrahedra with $D \le 0$ |
| `cell_jacobian_min` | the smallest tetrahedron determinant; negative means folded |

This is the strict folding measure (§4.2 explains why it catches folds the voxel Jacobian misses). It is computed when `--cell-metrics` is on, which the recipes force for validation and testing.

### 8.4 SDlogJ (`log_jacobian_std_positive`, `log_jacobian_std_positive_brain`)

$$\mathrm{SDlogJ} = \operatorname{std}\big\{\log J(x) : J(x) > 0\big\}$$

The brain version takes only voxels inside the mask; the standard deviation uses the population formula.

**What it means.**
- $\log J$ is the log volume change: 0 means unchanged, $+0.3$ means $e^{0.3} = 1.35$ (35% expansion), and $-0.3$ means $0.74$ (26% compression).
- SDlogJ is how much this volume change **varies from voxel to voxel**.

| SDlogJ | Typical field |
|---|---|
| ≈ 0 | uniform volume change (e.g. a global scaling) |
| 0.25 | smooth: neighbouring regions grow or shrink by similar amounts |
| 0.6–0.9 | noisy: neighbouring voxels expand and compress strongly in alternation. This is what makes warped images grainy, and it usually comes with folds |

Learn2Reg reports this measure for every method, so it is a recognised smoothness score.

**Two caveats.**
- Folded voxels ($J \le 0$) have no logarithm and are left out. A folding field can therefore look *better* on SDlogJ than it is, so always read it together with fold % and cellB.
- The brain version reads higher than the whole-grid version, because the background is nearly undeformed ($\log J \approx 0$), which pulls the whole-grid spread down.

Report the measured value for every method with the same mask definition.

### 8.5 The sweep summary

`summarize_sweep.py` lists, for every run of a sweep, the epoch with the best validation Dice together with its fold %, cellB, and SDlogJ, so accuracy and regularity can be read side by side.

### 8.6 Accuracy measures (for completeness)

| Measure | Definition |
|---|---|
| **Dice** | Per label $l$: $2|\hat m_l \cap f_l| / (|\hat m_l| + |f_l|)$, where the moving labels are warped with nearest-neighbour sampling, over the full fixed grid. The foreground average is over the labels present. `prealigned_dice` is the same before deformable registration (after rigid, if used) |
| **NCC, MSE** | Image agreement between the warped moving image and the fixed image, inside the fixed mask |
| **HD95, ASSD, SSIM, PSNR, MAE/RMSE** | Surface-distance and image measures in `additional_metrics.txt`; definitions in `metric_definitions.json` next to each test result |

---

## 9. One-page summary

| Name | Equation (short) | Acts on | Purpose |
|---|---|---|---|
| diffusion | $\operatorname{mean}\lVert\nabla w\rVert^2/9$ | stage field / velocity | smooth everywhere; main knob |
| bending | $\sum_a \operatorname{mean}(\partial_a^2 w)^2 + 2\sum_{a<b}\operatorname{mean}(\partial_a\partial_b w)^2$ | stage field / velocity | penalize curvature; affine is free |
| Jacobian | $\operatorname{mean}\,\mathrm{relu}(\varepsilon - J)^2$ | cumulative displacements | un-fold voxels (central differences) |
| cell Jacobian | $\tfrac16\sum_t \operatorname{mean}\,\mathrm{relu}(\varepsilon - D_t)^2$ | cumulative displacements | un-fold cells (adjacent voxels, 6 tetrahedra) |
| capacity | $\operatorname{mean}_j\,\mathrm{relu}(m_j - 1)^2$ | attention weights | no many-to-one matching |
| inverse | $\operatorname{mean}\lVert u_{ab} + u_{ba}\circ\varphi_{ab}\rVert^2$ | final forward and reverse fields | symmetric, invertible |
| fold % | share of voxels with $J \le 0$ | final field, whole grid (and brain) | folding as papers report it |
| cellB | share of brain-touching cells with any $D_t \le 0$ | final field | strict folding in the anatomy |
| SDlogJ | $\operatorname{std}(\log J)$ over $J > 0$ | final field, brain (and whole grid) | roughness of volume change |
