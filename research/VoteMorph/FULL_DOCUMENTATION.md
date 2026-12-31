# VoteMorph — full documentation

Revision 3 · updated 10 September 2026

## Contents

- [1. Models and entry points](#1-models-and-entry-points)
- [2. Installation and first checks](#2-installation-and-first-checks)
- [3. Dataset contract and pair selection](#3-dataset-contract-and-pair-selection)
  - [Split-specific image, mask and label folders](#split-specific-image-mask-and-label-folders)
  - [Generate train and validation pairs from an image list](#generate-train-and-validation-pairs-from-an-image-list)
  - [Label mapping](#label-mapping)
  - [Grid and intensity checks](#grid-and-intensity-checks)
- [4. Rigid prealignment on or off](#4-rigid-prealignment-on-or-off)
- [5. Volume size, patch size and registration levels](#5-volume-size-patch-size-and-registration-levels)
  - [Stage composition](#stage-composition)
  - [Displacement and velocity reconstruction](#displacement-and-velocity-reconstruction)
  - [Sparse-to-dense interpolation semantics](#sparse-to-dense-interpolation-semantics)
- [6. Feature and graph ablations](#6-feature-and-graph-ablations)
  - [Feature extractor](#feature-extractor)
  - [Within-image GNN selection](#within-image-gnn-selection)
  - [Sharing fixed and moving GNN weights](#sharing-fixed-and-moving-gnn-weights)
  - [Cross-image correspondence improvements](#cross-image-correspondence-improvements)
- [7. Losses, folding and optional inverse consistency](#7-losses-folding-and-optional-inverse-consistency)
  - [Folding measurements and penalties](#folding-measurements-and-penalties)
  - [Inverse consistency](#inverse-consistency)
  - [Folding-constrained checkpoint selection](#folding-constrained-checkpoint-selection)
- [8. Training, reporting and resume](#8-training-reporting-and-resume)
  - [Startup table and live progress](#startup-table-and-live-progress)
  - [Epoch results and checkpoints](#epoch-results-and-checkpoints)
- [9. Inference and saved-output evaluation](#9-inference-and-saved-output-evaluation)
  - [Test pair manifests and optional labels](#test-pair-manifests-and-optional-labels)
  - [Inference configuration, progress and final results](#inference-configuration-progress-and-final-results)
- [10. Smoke tests and ablation workflows](#10-smoke-tests-and-ablation-workflows)
- [11. Memory controls](#11-memory-controls)
- [12. Complete command-line reference](#12-complete-command-line-reference)
  - [Model settings — training, smoke and profiler](#model-settings--training-smoke-and-profiler)
  - [Loss settings — training, smoke and profiler](#loss-settings--training-smoke-and-profiler)
  - [Shared data/runtime settings — training, inference and smoke](#shared-dataruntime-settings--training-inference-and-smoke)
  - [Training-only settings](#training-only-settings)
  - [Inference settings beyond shared data/runtime arguments](#inference-settings-beyond-shared-dataruntime-arguments)
  - [Smoke settings beyond shared model, loss and data/runtime arguments](#smoke-settings-beyond-shared-model-loss-and-dataruntime-arguments)
  - [Profiler settings beyond model and loss arguments](#profiler-settings-beyond-model-and-loss-arguments)
  - [Pair-generation settings](#pair-generation-settings)
- [13. Module map and extension points](#13-module-map-and-extension-points)
- [14. Verification and interpretation](#14-verification-and-interpretation)
- [15. Method references](#15-method-references)

This project trains full-volume, single-device deformable registration models. It supports six model variants and switchable feature, graph, correspondence and regularization improvements. Every prediction registers the moving subject to the fixed subject. Configuration and exact pair manifests are saved with checkpoints.

The full study workflow is in `../task_recipes/` (see its README).

## 1. Models and entry points

| Model name | Active stages, in order | Field predicted at each stage |
| --- | --- | --- |
| `votemorph_disp` | Fine | Displacement coefficients |
| `votemorph_svf` | Fine | Stationary velocity coefficients |
| `votemorph_coarsetofine_disp` | Coarse, fine | Displacement coefficients |
| `votemorph_coarsetofine_svf` | Coarse, fine | Stationary velocity coefficients |
| `votemorph_coarsetofinest_disp` | Coarse, fine, finer | Displacement coefficients |
| `votemorph_coarsetofinest_svf` | Coarse, fine, finer | Stationary velocity coefficients |

For every model name `NAME` in this table, the project contains:

| File pattern | Purpose |
| --- | --- |
| `model/NAME.py` | Model class |
| `train_NAME.py` | Training entry point |
| `infer_NAME.py` | Inference entry point |
| `run_train_NAME.sh` | Training shell launcher |
| `run_test_NAME.sh` | Inference shell launcher |
| `run_smoke_test_NAME.sh` | Complete one-epoch pipeline check |

For example, the new three-stage SVF scripts are `train_votemorph_coarsetofinest_svf.py`, `infer_votemorph_coarsetofinest_svf.py`, `run_train_votemorph_coarsetofinest_svf.sh`, `run_test_votemorph_coarsetofinest_svf.sh`, and `run_smoke_test_votemorph_coarsetofinest_svf.sh`. The displacement version replaces `svf` with `disp`.

Generic entry points are `train_votemorph.py --model NAME` and `infer_votemorph.py --checkpoint FILE`. A model-specific entry point rejects another model's checkpoint or `--model` selection. There is no DDP, process spawning for training, or patch stitching. The Python entry points call the implementation directly.

## 2. Installation and first checks

Use Python 3.10 or newer and install a PyTorch build appropriate for your machine. Core requirements do not include ANTs:

```bash
python -m pip install -r requirements-registration.txt
```

Rigid prealignment additionally needs ANTsPy, whose package name is `antspyx` and import name is `ants`:

```bash
python -m pip install -r requirements-rigid.txt
```

No PyTorch Geometric, torch-scatter, torch-cluster or pystrum installation is needed by the active pipeline. The GNN operators use PyTorch; neighbor search uses SciPy cKDTree. CUDA availability is determined by the installed PyTorch build. The program raises an error if CUDA is requested but unavailable.

Run from the extracted `VoteMorph` directory. Shell launchers change into this directory, so supply absolute data, checkpoint and manifest paths when calling a launcher from elsewhere. Set `PYTHON=/path/to/python` if a shell launcher should use a particular interpreter.

```bash
python train_votemorph.py --help
python infer_votemorph.py --help
python -m unittest discover -s tests -v
bash run_all_smoke_tests.sh --device cpu --synthetic
```

The unit suite marks unavailable runtime dependencies as skipped. A skipped pipeline test is not evidence of a working training run. Install `requirements-test.txt` to include optional rigid-test dependencies. A successful synthetic run establishes execution on its small grid, not memory fit or quality on real volumes.

## 3. Dataset contract and pair selection

All subject-specific files are 3D NIfTI images. Supply root, image, mask and label directories independently. Directory arguments may be absolute or relative to the root. Each generated pair contains only `fixed` and `moving` filenames. For compatibility, the pair reader also accepts paths and extracts their basenames before loading:

```json
{"fixed": "subject_001.nii.gz", "moving": "subject_002.nii.gz"}
```

### Split-specific image, mask and label folders

The JSON selects filenames. The current split selects the image, brain-mask and segmentation folders under `--root-dir`:

| Split | Image folder / option | Mask folder / option | Label folder / option |
| --- | --- | --- | --- |
| Training | `imagesTr` / `--images-dir` | `masksTr` / `--masks-dir` | `labelsTr` / `--labels-dir` |
| Validation | `imagesVal` / `--val-images-dir` | `masksVal` / `--val-masks-dir` | `labelsVal` / `--val-labels-dir` |
| Testing | `imagesTs` / `--test-images-dir` | `masksTs` / `--test-masks-dir` | `labelsTs` / `--test-labels-dir` |

For example, validation subject `subject_101.nii.gz` uses `root_dir / val_images_dir / "subject_101.nii.gz"`, with the matching mask and label in `val_masks_dir` and `val_labels_dir`. Folder arguments may be relative to the root or absolute. The pair JSON's location does not determine the image root. The model never searches another split's folders if a selected file is missing.

Training-time validation, `--split val` inference and validation smoke evaluation all use the validation folders. New checkpoints save the validation folder settings; resume and inference restore them unless their `--val-*` arguments are explicitly overridden. For an older format-3 checkpoint without validation folder settings, the new `imagesVal`, `masksVal` and `labelsVal` defaults apply. Test inference uses the `--test-*` folders independently. Inference with `--split train` uses the training folders and requires `--allow-training-subjects`.

If validation subjects are physically stored in the training folders, explicitly pass `--val-images-dir imagesTr --val-masks-dir masksTr --val-labels-dir labelsTr`. The same rule applies to test overrides. `--without-labels` skips segmentation loading during inference, while the selected image and mask folders remain required.

The pair generator only writes JSON. It does not move or copy subject files. If its input lists all subjects in `imagesTr`, place the selected validation images, masks and labels in their validation folders before running with the defaults, or use explicit shared-folder overrides. Filename-based subject overlap checks still apply across splits.

The image, brain mask and segmentation of a subject have the same basename in their respective folders. Masks restrict input image intensities; they are different from segmentation labels used for supervision and Dice.

The default dataset description is `dataset.json` under `--root-dir`. Its registration lists determine the split:

```json
{
  "registration_train": [
    {"fixed": "subject_001.nii.gz", "moving": "subject_002.nii.gz"},
    {"fixed": "subject_002.nii.gz", "moving": "subject_003.nii.gz"},
    {"fixed": "subject_003.nii.gz", "moving": "subject_004.nii.gz"}
  ],
  "registration_val": [
    {"fixed": "subject_101.nii.gz", "moving": "subject_102.nii.gz"},
    {"fixed": "subject_102.nii.gz", "moving": "subject_103.nii.gz"}
  ],
  "registration_test": [
    {"fixed": "subject_201.nii.gz", "moving": "subject_202.nii.gz"}
  ]
}
```

Training uses `registration_train` by default. Validation uses `registration_val`. Inference defaults to `--split val`, which is suitable when test labels are unavailable. No subject-number cutoff, dataset identifier, or built-in random split is applied.

Alternatively, `--train-pairs-json`, `--val-pairs-json` and inference `--pairs-json` accept either a plain list of pair dictionaries or an object containing the corresponding `registration_train` or `registration_val` list. Explicit files take precedence over dataset-description lists. Use identical manifests for comparisons across methods.

`--train-pair-source adjacent` is optional: it takes the entire JSON `training` list in order and pairs consecutive entries. Each entry is a filename string or a dictionary with an `image` filename. It does not infer a train/validation boundary. Do not put validation subjects in that list.

Selection preserves list order. `--train-ratio r` takes the first `floor(r * count)` pairs, then `--train-limit` takes a prefix of that result. These are deterministic selections; only training iteration order is shuffled. A requested count larger than the available count raises an error. No pair is silently skipped. Duplicate ordered pairs, self-pairs and empty lists are rejected.

Training and validation must have disjoint subject basenames. Inference rejects training-subject overlap unless `--allow-training-subjects` is supplied. Test inference additionally rejects validation-subject overlap. A pair in the reverse direction is a different ordered pair, but subjects still participate in overlap checks.

### Generate train and validation pairs from an image list

Use the new standalone `create_registration_pairs.py` when the source description contains a `training` list of objects with `image`, `label` and `mask` paths. It extracts image basenames and splits subjects before generating pairs, preventing the same image from entering both splits. The output contains filenames only. The selected split determines which image, mask and label folders are used. Input labels/masks are not read or changed. See [PAIR_GENERATION.md](PAIR_GENERATION.md) for the complete function API, output schema, examples and integration steps.

```bash
python create_registration_pairs.py \
    --input-json /path/to/dataset.json \
    --output-dir /path/to/pairs \
    --train-ratio 0.8 --mode adjacent
```

Adjacent mode preserves JSON order within each split and creates `(first, second)`, `(second, third)` and so on. For random unique ordered pairs, use `--mode random --pairs-num 1000 --seed 42`; add `--shuffle-subjects` to randomize the subject split as well. `pairs_num` is the total across both splits, with `floor(pairs_num * train_ratio)` training pairs and the remainder validation pairs. Each split must have at least two images and enough distinct ordered pairs for its requested count. Self-pairs and repeated ordered pairs are rejected; reverse pairs are allowed within a split.

The three outputs are `registration_pairs.json` with both registration lists, `registration_train.json` with only its named list, and `registration_val.json` with only its named list. Existing files require `--overwrite` to replace. The combined file can be supplied as `--dataset-json`; the single-key files work with the updated explicit-manifest reader:

```bash
python train_votemorph_coarsetofinest_svf.py \
    --root-dir /path/to/data \
    --train-pairs-json /path/to/pairs/registration_train.json \
    --val-pairs-json /path/to/pairs/registration_val.json \
    --prealign none --device cuda --lam-diff 10 \
    --output-dir experiments/generated_pairs/training
```

Leave the training program's separate `--train-ratio` at its default 1.0 to use all generated training pairs; that existing flag subsamples pairs and does not perform the generator's subject split. Inference can use `--split val --pairs-json /path/to/pairs/registration_val.json`. Generated manifests contain no test list. Smoke tests require at least three training pairs and two validation pairs, which in adjacent mode requires at least four training and three validation images.

### Label mapping

The default mapping is the table in `data/trans.py`, currently integers 0 through 35. This is a fallback vocabulary, not a requirement on your dataset. Supply your label vocabulary explicitly when it differs:

```json
[0, 10, 20, 50]
```

```bash
python train_votemorph_svf.py \
    --root-dir /path/to/data --label-ids-json /path/to/label_ids.json \
    --prealign none --device cuda --lam-diff 10
```

Zero must be first and represents background. IDs must be unique nonnegative int32 integers; at most 32,767 classes are accepted. Original IDs map to consecutive indices in the given order. Unknown label values raise an error. The exact table is stored in the checkpoint, so inference does not need the original label-list file. Both index-valued and original-ID warped segmentations are exported.

The supervised training adapter requires image, mask and label files even when `--lam-dice 0`. That flag removes segmentation from the training objective; it does not turn the adapter into an unlabeled training dataset. Validation still uses labels for checkpoint selection. Unlabeled inference is supported separately.

### Grid and intensity checks

Images must be finite 3D volumes with valid, nonsheared affines. Each mask and segmentation must match its own image's shape and affine. Empty masks and constant foreground images are rejected. All fixed subjects must match the first training fixed image's shape, voxel basis and spatial units; different origins between different pairs are permitted. Fixed and moving images must declare matching spatial units.

`--normalization none` masks intensities but leaves foreground values unchanged. `minmax` uses foreground minimum and maximum; `robust` uses the first and 99th percentiles and clips to [0,1]; `zscore` uses foreground mean and standard deviation. Normalization is performed independently for fixed and prealigned moving images. Sheared grids must be resampled externally before using this pipeline.

## 4. Rigid prealignment on or off

Use `--prealign none` at training time for pairs already registered and resampled onto a common grid. This branch makes no ANTs calls and needs no ANTs installation. Within each pair, fixed and moving must have identical shapes and affines. Merely applying a rigid transform to a header is insufficient if the voxel grids still differ.

Use `--prealign rigid` to estimate one moving-to-fixed rigid transform with ANTsPy `ants.registration(..., type_of_transform='Rigid', aff_metric='mattes')`. The moving image, mask and training labels are resampled onto the fixed grid. Labels and masks use nearest-neighbor interpolation. No rigid step is hidden inside the neural model.

Rigid preparation is cached under `--cache-dir`. Cache keys include input filenames, file sizes/modification times, seed, label table and ANTs version. A file lock protects cache writes. Reusing the same valid cache across model ablations avoids repeating preparation. Registration cache format and model-checkpoint format are separate versions.

Prealignment and normalization are checkpoint settings. Inference restores them; there is deliberately no inference-only switch that changes the learned input distribution. To compare rigid versus no-rigid training, create two fresh experiments. Use rigid transforms consistently across methods for a controlled comparison.

## 5. Volume size, patch size and registration levels

The training unit is one entire fixed/moving volume pair and `--batch-size` must be 1. There is no `--patch-size` argument. The input volume size is read from the first fixed NIfTI file, saved in preprocessing metadata, and checked on subsequent pairs. To train at another volume size, create a consistently cropped/resampled dataset with correct affines and start a new run. Cropping must update the affine origin; resampling must update spacing and aligned masks/labels.

`--feature-scale 1|2|4` downsamples only the feature extractor's input. It does not crop the images, change the final output grid, or change the units of graph strides. Interpolation, image similarity and final deformation remain on the full fixed grid. This option changes the representation and is an architectural ablation.

The active stages are determined by the model name, not by U-Net `--depth`. Fine-only models never execute coarse or finer stages. Two-stage models never execute the finer stage.

| Stage | Node stride | Cross-image candidate K | Within-image GNN K override |
| --- | --- | --- | --- |
| Coarse | `--coarse-stride` (8) | `--coarse-k` (32) | `--coarse-intra-k` (0) |
| Fine | `--fine-stride` (4) | `--fine-k` (64) | `--fine-intra-k` (0) |
| Finer | `--finer-stride` (2) | `--finer-k` (32) | `--finer-intra-k` (0) |

A zero within-image override uses `--intra-k` (32). Positive stage overrides replace it. Within-image K values matter only with an enabled GNN. Cross-image K values always bound correspondence candidates. Every K is capped at the number of available nodes; within-image neighborhoods exclude the node itself.

Strides are scalar spacings in native voxel-index units. Active strides must strictly decrease. They need not divide the image dimensions. With dimensions `(I,J,K)` and stride `s`, there are `ceil(I/s)*ceil(J/s)*ceil(K/s)` nodes at coordinates 0, s, 2s, and so on within each axis. Halving a stride increases node count by approximately eight times. `--use-mm` changes distances and predicted vector units, but strides still count voxels.

For a smaller three-stage graph, explicitly start with 16/8/4 strides and 16/32/16 cross-image neighbors:

```bash
bash run_train_votemorph_coarsetofinest_svf.sh \
    --root-dir /path/to/data --dataset-json dataset.json \
    --prealign none --device cuda \
    --coarse-stride 16 --fine-stride 8 --finer-stride 4 \
    --coarse-k 16 --fine-k 32 --finer-k 16 \
    --coarse-intra-k 8 --fine-intra-k 16 --finer-intra-k 16 \
    --feature-mode pyramid --intra-gnn gated --share-gnn \
    --query-chunk 512 --epochs 200 \
    --output-dir experiments/three_stage_shared_gated/training
```

This is a memory-conscious starting configuration, not a demonstrated fit for any particular GPU. Changing stride changes the model's correspondence and deformation resolution and requires a new experiment.

### Stage composition

The pull warper is `warp(I, U)(x) = I(x + U(x))`. At the first active stage, the moving input is the prealigned moving image. At every later stage, the original prealigned image is warped by the current cumulative field, then its features are extracted again. The fixed image is encoded once and sampled for all active stages.

If `U_old` is the cumulative field and `u` is the next residual, composition is:

`U_new(x) = u(x) + U_old(x + u(x))`.

This order matches the later stage operating on the previously warped moving image. Residuals are not simply added. In SVF variants each stage velocity is interpolated on the full grid and integrated separately by scaling and squaring before composition. The composition of several integrated velocities is not reported as one stationary velocity.

The model returns `U_dense`, `Im_warp`, `regularization_fields`, `capacity`, cumulative `stage_displacements`, `stage_names`, `level_count`, and an optional `coarse_displacement`. SVF outputs also include the active stage velocity fields; `V_dense` is an alias only in the single-stage SVF variant. No production output contains a dense node-by-node attention matrix.

### Displacement and velocity reconstruction

The geometry audit found the core source consistent with the stated pull convention: tensor fields have shape `[B,3,I,J,K]`, components follow `(i,j,k)`, and `grid_sample` receives normalized coordinates in its required reverse component order. Its `bilinear` option performs trilinear interpolation for these 5D inputs. See the [PyTorch sampling documentation](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.grid_sample.html).

For displacement models, node outputs are converted to voxel components if needed and expanded to a dense displacement directly. For SVF models, the same expansion first produces a **dense velocity**. Scaling and squaring then computes a displacement approximating `exp(v) - identity`:

`u_0 = v / 2^T`, followed by `u_(t+1)(x) = u_t(x) + u_t(x + u_t(x))`, repeated T times.

The coarse and fine velocities are integrated separately, then their displacement maps are composed. Neither integrating sparse node vectors before reconstruction nor adding the separate velocities would implement the current model. `--svf-steps 0` performs no squaring: it returns the Euler displacement `u=v`. It should not be interpreted as an accurate exponential for large velocities. Scaling and squaring is described in [Dalca et al.](https://arxiv.org/abs/1805.04605).

Because both stage fields already cover the native fixed grid and use native voxel components, their magnitudes are **not multiplied by node stride** when reconstructed or composed. Physical predictions use the inverse fixed affine basis before dense reconstruction. A field resized between different voxel grids would need component rescaling, but that is a different operation.

`compose_displacements(first, second)` returns the displacement of `phi_second(phi_first(x))`. Therefore the actual stage call `compose_displacements(fine, coarse)` yields `phi_coarse(phi_fine(x))`. Applied to an image this matches warping the moving image by coarse, then warping that result by fine. Spatially varying, noncommuting affine fixtures are included to detect argument reversal; constant translations alone cannot detect it.

### Sparse-to-dense interpolation semantics

The default is a tensor-product cubic B-spline **coefficient** representation. Along each dimension it combines four adjacent coefficient indices with the standard cubic basis; the separable three-axis evaluation is equivalent to a 64-coefficient product. Boundary coefficients are replicated outside the finite lattice. This preserves constant fields throughout the grid and affine fields in the interior, but replicated boundaries flatten affine trends near the image edges. It is not the same boundary convention as every external registration package. The coefficient interpretation is also used by [ITK B-spline transforms](https://docs.itk.org/projects/doxygen/en/stable/classitk_1_1BSplineTransform.html), whose domain/boundary rules differ.

The head's coefficient at a node is generally **not** the value of the dense field at that node. For example, an isolated interior coefficient equal to 1 contributes `(2/3)^3 = 8/27` at its own location in three dimensions. This is appropriate for a learned B-spline parameterization trained through the dense warp. It would not satisfy a requirement for exact interpolation of externally supplied node correspondences. A coefficient-fitting step or a different interpolating basis would be needed for that different requirement.

The optional `rbf` implementation is **normalized Gaussian blending of K nearest node values**. It does not solve for RBF coefficients and should not be confused with a fitted RBF interpolator. A hard K-neighbor cutoff can replace one node abruptly as the query crosses a neighbor boundary, causing a jump when their values differ. The audit's three-point example has a jump of approximately 0.2384 as the query crosses the middle point, despite smooth Gaussian weights within each selected neighborhood.

For experiments emphasizing smooth deformation and low folding, use `--interpolator bspline`. The `rbf` option remains available as the previously defined ablation, with this limitation explicitly recorded. Neither B-spline reconstruction nor SVF integration on a sampled grid alone certifies a fold-free final mapping. Boundary extrapolation, discretization and interpolation must be assessed using the saved composite field.

## 6. Feature and graph ablations

New behavioral changes are optional. Fresh-run defaults use dense features, linear positional bias, no within-image GNN, shared cross-attention/head parameters, and zero weights for the new auxiliary, cell and inverse losses. Memory checkpointing remains enabled. Boolean flags accept both `--option` and `--no-option`; loss terms are disabled by a zero weight.

### Feature extractor

`--feature-mode dense` retains a shared U-Net with full decoder features. `--use-fpn` fuses decoder scales; `--no-use-fpn` uses its finest decoder head. Projection occurs before interpolation to avoid a large full-resolution concatenation.

`--feature-mode pyramid` uses encoder features directly, with 1×1 projections and optional top-down fusion. It does not build the decoder or its final full-resolution graph-feature output. For stride `s` and feature scale `f`, the selected encoder index is `min(depth-1, floor(log2(max(1,s/f))))`. Features are sampled with coordinates derived from stride-2 convolution centers, including odd image sizes and reduced feature inputs. Separate stages can select the same encoder level; the registration stages remain distinct.

In pyramid mode `--no-use-fpn` disables top-down fusion and uses the selected encoder map directly. Full-resolution early encoder activations still exist, so pyramid mode reduces one major memory source but does not eliminate all feature memory. Feature checkpointing recomputes encoding and node sampling during backward.

### Within-image GNN selection

These layers refine features after spatial graph construction and before cross-image attention. Select exactly one operator with `--intra-gnn`:

| Choice | Aggregation | Geometric features | Memory behavior |
| --- | --- | --- | --- |
| `none` | No GNN; features go directly to correspondence attention | Not applicable | Lowest additional cost |
| `sage` | Linear self term plus mean of spatial-neighbor features; ReLU | Spatial graph only | Sparse matrix multiplication, no full edge-feature tensor |
| `gated` | Learned edge gates followed by normalized weighted neighbor aggregation | Relative 3D position and distance | Chunked edge features with optional recomputation |
| `gatv2` | Multihead additive GATv2-form attention with a geometric edge embedding | Relative 3D position and distance | Chunked edge attention, usually costlier than mean aggregation |
| `edgeconv` | Edge MLP on central features and feature differences, then neighbor max | Optional relative 3D position and distance | Chunked edge MLP; fixed spatial connectivity |

All choices use the same directed spatial KNN construction, excluding self. The graph is fixed by node coordinates for a given grid; EdgeConv does **not** recompute neighbors in feature space. Its feature message follows the EdgeConv pattern, with optional geometry and a root/residual adaptation. This is not the complete dynamic-graph point-cloud architecture.

The GATv2 option uses dynamic additive attention scores over the fixed candidate edges. It is implemented directly in PyTorch, with optional geometric projection, LayerNorm and outer residual scaling; it is not a call to PyG `GATv2Conv` or a claim of reproducing a particular pretrained model.

`--gnn-geometry` adds geometry to gated, GATv2 and EdgeConv messages. `--no-gnn-geometry` removes those features while retaining the spatial graph. GraphSAGE only uses geometry for connectivity. Geometric offsets are normalized by the stage stride, or stride times mean voxel spacing with physical coordinates. This makes translations of the coordinate origin irrelevant to those messages; rotation invariance is not guaranteed.

`--gnn-depth` controls GNN layer count. `--gnn-norm` adds feature LayerNorm before each layer. The stack's output is `input + scale * refined`. `--gnn-residual-scale 0.1` sets its initial strength; `--gnn-learnable-scale` makes that scalar trainable without constraining it to remain positive. A fixed scale of zero bypasses its effect but still computes the stack; use `--intra-gnn none` to avoid that computation.

### Sharing fixed and moving GNN weights

Use `--gnn-branches both --share-gnn --gnn-per-level` for shared fixed/moving weights at each stage. The same module object is called on both images, so both branches update the same parameters. Coarse, fine and finer have different modules. `--gnn-per-level` is already the default.

| Configuration | Parameters shared |
| --- | --- |
| `--share-gnn --gnn-per-level` | Fixed/moving within each stage; stages independent |
| `--no-share-gnn --gnn-per-level` | Independent fixed/moving and stage modules |
| `--share-gnn --no-gnn-per-level` | One GNN reused by both branches and all stages |
| `--no-share-gnn --no-gnn-per-level` | One fixed GNN and one moving GNN, each reused across stages |

`--gnn-branches fixed` or `moving` enables refinement on only one branch. The image feature extractor is shared between branches regardless of GNN sharing. `--separate-heads` and `--separate-attention` independently control sharing across registration stages for the node head and cross-image attention.

For fair operator ablations in this revision, connectivity is identical across all GNN choices. The earlier optional GraphSAGE implementation symmetrized the graph with duplicate-edge weighting; this revision uses directed KNN means. A newly trained `sage` run is therefore not an exact reproduction of that earlier graph implementation.

### Cross-image correspondence improvements

Cross-image attention still uses bounded spatial candidates, not a dense `[B,N,N]` mask. Query chunking changes execution memory without changing graph connectivity. Radius mode first takes up to stage K neighbors, then filters by distance; geometric empty neighborhoods fall back to the nearest candidate. Applying brain-support masking can subsequently empty a row, which is handled safely.

`--position-bias none|linear|mlp` selects the positional score bias. Linear uses 3D offsets. MLP uses offsets and Euclidean distance with hidden width `--position-hidden`. `--normalize-position` scales offsets and the head's initial correspondence delta by the stage spatial scale. It does not change the final vector units.

`--mask-attention` excludes moving candidates outside moving brain support. Later stages use the cumulatively warped moving mask. Within-image graph messages also exclude neighbors outside their own branch's support. Fixed support weights the incoming-capacity contributions; it does not remove every outside fixed query from the model. An all-invalid row has zero attention and zero initial expected displacement, but its learned head can still predict from local context. The final deformation is never multiplied by a binary mask.

`--match-uncertainty` adds three head inputs: normalized attention entropy, correspondence spatial variance divided by stage scale squared, and valid-candidate fraction. These are descriptive confidence signals, not calibrated probabilities of registration correctness. They do not require ground-truth correspondences.

The capacity term accumulates incoming mean attention mass across **all** chunks before penalizing overload above one. It is averaged across active stages. Setting `--lam-cap 0` avoids computing this penalty in training; regular inference also skips it.

## 7. Losses, folding and optional inverse consistency

The objective is the sum of nine named components multiplied by their `lam_*` weights. The table printed after an epoch shows raw components and the weighted total, so raw rows need not sum to the displayed total. LNCC, MI, NMI and CCRE are negated similarity objectives, so a negative total is not inherently an error.

| Component | Weight default | Scope |
| --- | --- | --- |
| `sim` | 1 | Final learned-warp image similarity: LNCC, MSE, hybrid, MI, NMI, CCRE, NGF or MIND |
| `aux_sim` | 0 | Mean similarity of nonfinal cumulative stages, optionally evaluated on a smaller grid |
| `diff` | 0.01 | Mean first-derivative energy of stage fields |
| `bend` | 0.01 | Mean second-derivative energy of stage fields |
| `jac` | 0.02 | Soft central-difference determinant penalty on cumulative transformations |
| `cell_jac` | 0 | Soft six-tetrahedron cell determinant penalty |
| `cap` | 0.005 | Incoming correspondence-capacity overload |
| `dice` | 2 | Label-supervised differentiable foreground Dice |
| `inverse` | 0 | Forward/reverse learned-transform consistency |

### Image similarity options

`--sim-loss` selects the `sim` term; the same choice is used for `aux_sim`. All options respect `--mask-similarity`. Each value is minimized.

| Value | Loss | Notes |
| --- | --- | --- |
| `lncc` | -(local squared correlation) | Mono-modal. Window set by `--lncc-window`. |
| `mse` | Mean squared intensity difference | Mono-modal; sensitive to intensity scale. |
| `hybrid` | alpha·LNCC + (1-alpha)·MSE | `--sim-alpha` sets alpha. |
| `mi` | -Mutual information | Multimodal. 32-bin Gaussian Parzen joint histogram. |
| `nmi` | -(H(A)+H(B))/H(A,B) | Multimodal; normalized MI (Studholme), less sensitive to overlap size. Range about [-2,-1]. |
| `ccre` | -Cross-cumulative residual entropy | Multimodal (Wang et al., 2005). Uses the joint survival function P(moving>λ, fixed=u) from the same 32-bin histogram. Not symmetric in the two images. |
| `ngf` | mean(1 - cos²θ) between image gradients | Gradient orientation / normalized gradient fields (Haber and Modersitzki). Multimodal; edge parameter ε = 0.01 on the [0,1] scale. Range [0,1]. |
| `mind` | Mean squared MIND-SSC descriptor difference | Multimodal (Heinrich et al., 2013). 12 self-similarity channels, dilation 2, patch radius 1. |

Before computing the five multimodal losses, each image is rescaled to [0,1] using its own minimum and maximum inside the mask. The range is detached, so this scaling does not depend on the `--normalization` setting. The MI, NMI and CCRE histograms are accumulated in voxel chunks with gradient checkpointing, which keeps full-volume memory bounded. The bin count, NGF ε and MIND radius/dilation are constructor defaults in `model/losses.py`, not command-line flags. The `lam_sim` default of 1 was tuned for LNCC, and these losses have different scales, so retune `--lam-sim` relative to the regularizers when you switch.

Diffusion and bending act on interpolated velocities for SVF models and interpolated displacements for displacement models, averaged over stages. `--physical-regularization` converts vectors and spatial derivatives through the fixed affine basis; it requires millimeter headers. Without it, these derivatives use voxel components and voxel-index steps. Changing units can change useful loss weights.

`--lam-aux-sim 0.25 --aux-sim-scale 2` adds supervision to every nonfinal cumulative stage using a grid downsampled by approximately two. Displacement components are rescaled to that grid before warping. This term requires a multi-stage model; it raises an error for fine-only models when its weight is positive. A scale of one keeps the native grid.

`--dice-loss hybrid` evaluates all active cumulative stages with normalized positive stage weights. `--dice-loss coarse`, `fine`, or `finer` selects the named stage. **Fine is the middle cumulative output in a three-stage model.** Use `--dice-loss final` to always supervise the last stage. Selecting an absent stage raises an error when Dice is enabled. Foreground channels are processed in `--dice-chunk` blocks with optional activation recomputation rather than creating every one-hot channel at once.

### Folding measurements and penalties

The existing Jacobian estimate uses central finite differences internally and one-sided differences at image boundaries. `--jac-margin m` penalizes `relu(m - detJ)^2`. `--jac-loss all` averages over all cumulative stage fields; `final` evaluates only the final composite. The same stage selection and margin apply to the optional cell penalty.

`--cell-metrics` adds complementary cell measurements. Each voxel cube is split into six consistently oriented tetrahedra around one fixed body diagonal. A cell is marked folded if any tetrahedron has a nonpositive oriented determinant. The outputs are `cell_fold_fraction`, `tetrahedron_nonpositive_fraction`, `cell_jacobian_min` and `cell_fold_fraction_brain`. The brain cell region includes a cell if any of its eight corners is in the mask.

`--lam-cell-jac` enables the corresponding differentiable soft penalty. This is an explicitly defined six-tetrahedron diagnostic and regularizer. It is **not** the ten-stencil digital-diffeomorphism criterion or its non-diffeomorphic-volume statistic, and is not a proof of global injectivity. Positive central-difference Jacobians can miss alternating cell-scale inversions, so the two measurements should be reported separately. SVF scaling and squaring on a sampled grid also does not establish an unconditional zero-fold guarantee.

### Inverse consistency

`--lam-inverse 0.01` enables a second model prediction with fixed/moving roles exchanged on the common prealigned grid. `--inverse-mode displacement` penalizes residual displacement from composing the learned forward and reverse transforms in both orders. `--inverse-mode gradient` penalizes spatial derivatives of those residuals instead. This is a finite-grid, GradICON-style objective, not an exact reimplementation of the paper's sampling scheme.

Both modes exclude points whose first mapping leaves the grid; gradient mode further excludes neighborhoods touching those invalid samples. `--inverse-border` crops an additional boundary region. Invalid settings or an empty valid interior raise an error. Gradient-only consistency does not penalize a spatially constant composition error such as a residual translation; displacement mode does.

This regularizes the learned prealigned residuals, not a second independently estimated rigid registration. It increases memory and compute through another forward graph. Set `--lam-inverse 0` to remove it. It does not introduce a reverse-direction inference output or double the number of evaluated pairs.

## 8. Training, reporting and resume

Training uses AdamW, one device, a seeded shuffled loader, finite-loss/gradient checks, optional clipping, and BF16/FP16 autocast on CUDA. Geometry, sampling and sensitive reductions use FP32. CUDA `auto` chooses supported BF16, otherwise FP16 with a gradient scaler. CPU uses float32. Seeds are recorded, but CUDA grid sampling and multithreaded rigid registration are not guaranteed to be bitwise reproducible.

### Startup table and live progress

Every training entry point prints a bordered setup table before preparing the training and validation datasets. It includes the model, starting/total epoch range, remaining epochs, validation schedule, pair and subject counts, batch size, full-volume grid, device/GPU, precision, prealignment, normalization, optimizer and learning rate, GNN choice/sharing, stage strides and cross-image neighbor counts, all six training/validation data folders and output directory. Long paths wrap inside the table. On resume, the epoch range and current optimizer learning rate come from the checkpoint.

A phase header such as `Epoch 7/200 | Training | 314 batches` identifies each bar. Both training and validation show completed/total batches, percentage, elapsed time and estimated time remaining for that phase. Training shows running mean total loss and current learning rate. Validation shows running mean total loss, foreground Dice and the percentage of nonpositive Jacobian determinants (`fold`). These use the existing loss and metric calculations. Full-volume training has one pair per batch.

Progress is enabled by default and uses only Python's standard library. Interactive terminals refresh one line; output redirected to a file prints ordinary newline-separated updates at the start, after the first batch, periodically (at least 30 seconds between intermediate updates), and at completion. The bar advances only after a batch finishes. ETA includes loading and computation observed in that phase and is unavailable until its first completed batch. On narrow terminals, optional live metrics that do not fit are omitted; the complete epoch results table remains available. Errors close the current bar with `FAILED` or `INTERRUPTED` and propagate normally.

Use `--no-progress` to disable the batch bars while keeping the setup table, epoch headings and results tables. `--progress-interval 2` limits intermediate terminal redraws to once every two seconds; the first/final batch still updates immediately. The interval must be positive and finite. These options also apply to all smoke scripts:

```bash
python train_votemorph_coarsetofinest_svf.py \
    --root-dir /path/to/data --prealign none --device cuda --lam-diff 10 \
    --progress-interval 2 --output-dir experiments/progress_example/training

bash run_smoke_test_votemorph_coarsetofinest_svf.sh \
    --root-dir /path/to/data --device cuda --prealign none --no-progress
```


### Epoch results and checkpoints

After each epoch, a bordered terminal table displays training and validation columns for pair counts, weighted total loss, all nine loss components, foreground Dice, nonpositive Jacobian percentage and optional folded-cell percentage. Learning rate, training time, validation time and peak allocated CUDA memory appear above the table. Checkpoint changes appear below it.

Validation runs every `--val-every` epochs and on the final requested epoch. Missing validation results are shown as unavailable on other epochs. `--train-metrics` enables additional training Dice and folding calculations; otherwise those training cells show `n/a`. Disabled loss terms display zero. Cell metrics show `n/a` unless enabled.

Training metrics are averages of predictions encountered during optimization, not a second full-dataset evaluation of final epoch weights. Training Dice uses prealigned labels and the learned field; with rigid preparation it therefore includes the preparation label resampling. Validation Dice uses original moving labels resampled once by the composite rigid-plus-learned transformation, and its folding metrics also use that composite. Validation loss components use the same learned-residual objective as training. This distinction matters when interpreting the side-by-side metrics.

`history.csv` records these values with fractions, not display percentages. Training time excludes validation; CUDA peak is captured before validation. `config.json`, `train_pairs.json`, `val_pairs.json` and `training_result.json` record the run. Checkpoint files are written atomically:

| Checkpoint | Meaning |
| --- | --- |
| `last.pt` | Most recent complete epoch |
| `best.pt` | Best validation Dice |
| `epoch_NNNN.pt` | Periodic checkpoint if `--save-every` is positive |

New training directories must be empty. Use a different `--output-dir` for each ablation. Resume with a larger **total** epoch target:

```bash
python train_votemorph_coarsetofinest_svf.py \
    --device cuda --resume experiments/three_stage_shared_gated/training/last.pt \
    --epochs 300 --query-chunk 256
```

Resume restores weights, optimizer, scheduler, scaler where applicable, random states, pair manifests, preprocessing, architecture, loss and checkpoint selection. It requires companion best-checkpoint files when the saved state references them. Architecture, loss-weight, split and preprocessing overrides are rejected. Safe memory overrides are query chunk, feature/attention/geometry checkpointing, Dice chunk and loss checkpointing. Both positive and negative boolean overrides are recognized.

Runtime paths, device, precision, workers, threads and training controls such as reporting intervals may be supplied. The model/loss/preprocessing dictionaries in `config.json` are authoritative restored settings; `training_controls` additionally records parsed invocation controls. Changing runtime precision may change numerical results and should be recorded in an ablation report.

The scheduler halves learning rate after four unimproved validation checks (`--scheduler-patience 3`, cooldown 2). `--patience` controls early stopping separately and counts validation checks; zero disables it. `--no-scheduler` disables the scheduler for a fresh run.

## 9. Inference and saved-output evaluation

Inference registers only moving to fixed. Architecture, label mapping and preprocessing come from the checkpoint. Unspecified data paths are also restored; explicitly supplied locations override them, allowing a dataset to be moved. The default inference split is labeled validation:

```bash
bash run_test_votemorph_coarsetofinest_svf.sh \
    --device cuda \
    --checkpoint experiments/three_stage_shared_gated/training/best.pt \
    --split val --limit 2 --cell-metrics \
    --output-dir experiments/three_stage_shared_gated/inference
```

The launchers test `best.pt`. `--query-chunk` is an inference memory override; other model options are restored.

For unlabeled test data:

```bash
python infer_votemorph.py \
    --device cuda --checkpoint /path/to/training/best.pt \
    --split test --without-labels \
    --test-images-dir imagesTs --test-masks-dir masksTs
```

Images and masks remain required, but no segmentation is loaded and Dice is explicitly unavailable. Test directories default to `imagesTs`, `masksTs` and `labelsTs`, independently of the training and validation folders. Explicit `--test-*` options override these defaults. Missing files raise an error; there is no automatic search in another split. For custom evaluation pairs, pass `--pairs-json /path/to/pairs.json`.

### Test pair manifests and optional labels

Each model has an `infer_MODEL.py` entry point listed in section 1; the corresponding `run_test_MODEL.sh` forwards the same inference arguments. Use a checkpoint trained with the matching model. The generic `infer_votemorph.py` reads the model choice from the checkpoint.

`--test-pairs-json /path/to/registration_test.json` selects the test split automatically and reads files from `imagesTs`, `masksTs` and `labelsTs` under the selected root, or their explicit `--test-images-dir`, `--test-masks-dir` and `--test-labels-dir` overrides. It is mutually exclusive with `--pairs-json` and rejects an explicit `--split val` or `--split train`. The previous `--pairs-json FILE --split test` syntax remains supported. With neither an explicit split nor this shortcut, inference defaults to validation.

The file contains only filenames and may be a keyed object or a plain list:

```json
{
  "registration_test": [
    {"fixed": "subject_401.nii.gz", "moving": "subject_402.nii.gz"}
  ]
}
```

An example file is included at `examples/inference/registration_test.json`. Test subjects must be disjoint from the training and validation subjects saved in the checkpoint. To evaluate validation pairs, use `--pairs-json registration_val.json --split val` and the validation folders instead.

With segmentation labels available for both fixed and moving subjects:

```bash
python infer_votemorph_coarsetofinest_svf.py \
    --checkpoint /path/to/training/best.pt \
    --root-dir /path/to/data \
    --test-pairs-json /path/to/registration_test.json \
    --test-images-dir imagesTs --test-masks-dir masksTs --test-labels-dir labelsTs \
    --device cuda --output-dir experiments/test_labeled
```

Without segmentation labels, use the same command with `--without-labels`. For example:

```bash
python infer_votemorph_coarsetofinest_svf.py \
    --checkpoint /path/to/training/best.pt \
    --root-dir /path/to/data \
    --test-pairs-json /path/to/registration_test.json \
    --without-labels --device cuda --output-dir experiments/test_unlabeled
```

| Behavior | Labels available (default) | `--without-labels` |
| --- | --- | --- |
| Images and brain masks | Required for both subjects | Required for both subjects |
| Segmentation labels | Required for both subjects | Not opened; labels folder need not exist |
| Model inputs | Images and masks; no segmentation input | Same |
| Warped image and deformation exports | Written | Written |
| Image similarity, Jacobian/folding and timing metrics | Written | Written |
| Warped segmentation and mean/per-label Dice | Written | Omitted; Dice reported as null with zero contributing pairs |

The segmentation label vocabulary and preprocessing are restored from the checkpoint. No model retraining is needed to infer without labels. Missing labels are not silently ignored in the default labeled mode. For a mixture of labeled and unlabeled pairs, use separate calls or disable label evaluation for the entire call. Brain masks are separate files and remain required even without segmentations.

### Inference configuration, progress and final results

All six inference entry points print a wrapped configuration table before data preparation. It shows the loaded model/checkpoint and checkpoint epoch, selected split, pair manifest and pair/subject counts, volume grid, GPU/device/precision, segmentation availability, checkpoint preprocessing, stage strides and KNN values, GNN settings, query chunk, actual split folders and output directory. With `--without-labels`, the table explicitly shows that the labels folder is not loaded.

After data/model preparation, testing displays a pair progress bar. Validation and training-set inference use corresponding phase names. The bar shows completed/total pairs, percentage, elapsed time and ETA. Running metrics include foreground Dice when labels are enabled, brain NCC, nonpositive-Jacobian percentage (`fold`) and mean model forward seconds per pair (`s/pair`). Values are means over completed pairs with valid measurements; unavailable values show `n/a`.

A pair counts as complete after its forward pass, metric calculation and output-file writing. The bar's elapsed time and ETA therefore include evaluation and file I/O. The separately reported forward time continues to measure the model forward only, including first-use graph construction and excluding rigid preparation and image export. `evaluation_seconds` in `summary.json` records the pair-loop wall time; `preparation_seconds` records dataset preparation. Neither is the total process duration including checkpoint/model loading and startup.

At completion, a results table displays means, population standard deviations and valid/total pair counts for NCC, MSE, nonpositive Jacobians over the full grid and brain mask, mean Jacobian, forward time and peak allocated CUDA memory. Optional cell-fold metrics are displayed when enabled. Labeled runs additionally show foreground Dice, prealigned Dice and a per-label Dice table in original label IDs. Pair counts can differ per label because a label absent from both segmentations is excluded. An unavailable score is not printed as zero. Without labels, Dice is explicitly marked as not evaluated and the label table is omitted.

The final tables are printed to the console and saved as `console_results.txt` in the run directory. Existing per-pair CSV/JSON results remain available.

Progress is enabled by default and requires no additional package. The same `--no-progress` and `--progress-interval` options used by training are now accepted by inference. Disabling bars retains the setup and final tables. Interactive terminals refresh one line; redirected logs use periodic newline updates. Narrow terminals may omit optional live metrics that do not fit; the final tables retain all reported metrics. Smoke scripts forward the selected progress settings to both training and inference.

```bash
python infer_votemorph_coarsetofinest_svf.py \
    --checkpoint /path/to/training/best.pt --root-dir /path/to/data \
    --test-pairs-json /path/to/registration_test.json \
    --device cuda --progress-interval 2 --output-dir experiments/test_results
```

Add `--without-labels` for test data without segmentations. Use `--no-progress` for tables only. Segmentation flags and progress controls do not change the model's predictions or the metric definitions.

Each inference call creates a unique `run_*` directory containing exact `pairs.json`, `run_config.json`, a model-named CSV, `summary.json` and `console_results.txt`. Each pair has `pair_XXXXX/moving_to_fixed/`:

| Output | Meaning |
| --- | --- |
| `fixed.nii.gz`, `moving.nii.gz` | Original masked images with native geometry |
| `fixed_mask.nii.gz` | Original fixed brain support |
| `prealigned_moving.nii.gz` | Moving image on the fixed grid before the learned warp |
| `warped_image.nii.gz` | Original moving image resampled once by the complete transformation |
| `fixed_labels.nii.gz`, `moving_labels.nii.gz` | Original labels encoded as label-table indices, when available |
| `warped_labels.nii.gz` | Final index-valued segmentation |
| `warped_labels_original_ids.nii.gz` | Final segmentation in the original label vocabulary |
| `learned_displacement_voxel.nii.gz` | Learned cumulative residual in fixed voxel components `(i,j,k)` |
| `displacement.nii.gz` | Complete fixed-domain pull displacement in physical RAS components |
| `jacobian.nii.gz` | Central-difference determinant of the complete transformation |
| `transforms.json`, `metrics.json` | Coordinate conventions, transform order and numerical results |
| `ants_*.nii.gz`, `rigid_transform.mat` | ANTs replay transformations when rigid preparation is enabled |

Both vector exports use `[I,J,K,1,3]` NIfTI shape on the fixed grid. Physical RAS components are distinct from ANTs LPS transform coordinates; use the ANTs files and ordering in `transforms.json` for ANTs replay. Describe physical lengths as millimeters only when the NIfTI units declare millimeters.

Dice is calculated over the fixed grid with nearest-neighbor label resampling, excluding background and classes absent from both segmentations. Per-label columns use original IDs. Nonpositive Jacobian fractions are calculated on the complete unmasked field over the full grid and fixed brain region. Cell metrics are optional and separate from central-difference estimates.

NCC/MSE compare normalized fixed and learned-warp prealigned moving images within the fixed mask. Model timing includes first-use graph construction and excludes rigid preparation and file I/O. Rigid preparation time is recorded separately. Peak CUDA memory is allocated memory, not total card use. Summary standard deviations are population standard deviations across pairs.

Recompute Dice and folding from exported files without loading model weights:

```bash
python evaluate_votemorph.py \
    --inference-dir /path/to/inference/run_XXXX --cell-metrics
```

This writes `reevaluation/`; original forward-time and image-similarity measurements are preserved rather than recomputed. By default, cell computation follows the inference run configuration; explicit `--cell-metrics` or `--no-cell-metrics` overrides it. Use matching grids, preprocessing, derivative estimators, label tables and regions when comparing registration methods.

## 10. Smoke tests and ablation workflows

Each model smoke script performs exactly:

1. Select three training pairs and two validation pairs; validate files and subject separation.
2. Train one epoch and validate.
3. Save and reload the selected checkpoint.
4. Infer two labeled validation pairs by default.
5. Check CSV counts, finite results, NIfTI geometry and deformation shapes.
6. Reevaluate saved Dice and folding, requiring numerical agreement.

To run all six on existing aligned data:

```bash
bash run_all_smoke_tests.sh \
    --device cuda --root-dir /path/to/data --dataset-json dataset.json \
    --prealign none
```

To run only one new model:

```bash
bash run_smoke_test_votemorph_coarsetofinest_disp.sh \
    --device cuda --root-dir /path/to/data --prealign none \
    --feature-mode pyramid --intra-gnn gated --share-gnn
```

The real-data smoke does not reduce volume size or production architecture. Supply smaller channels, coarser strides or other options if needed. Synthetic mode creates 24×28×24 volumes and changes defaults to feature channels 8, base channels 4, depth 2, heads 2, cross K values 4/8/4, intra K 4, query chunk 64 and no rigid step. Explicit flags override those defaults. Strides retain 8/4/2 defaults.

```bash
bash run_all_smoke_tests.sh --device cpu --synthetic
bash run_ablation_smoke_tests.sh --device cuda
```

The ablation smoke launcher runs the three-stage SVF model on synthetic data for all five GNN choices, with pyramid features, normalized nonlinear position bias, mask/uncertainty inputs, separate heads/attention, shared GNN branches, normalization/residual scaling, physical settings, auxiliary similarity, cell loss/metrics, inverse consistency and folding-constrained checkpoint selection. It is an integration stress check with several options enabled together, not an isolated scientific ablation. User flags at the end override its preset. A feasibility failure is reported as a failure, with the best-Dice checkpoint retained.

For a baseline GNN sweep across every model:

```bash
bash run_all_smoke_tests.sh --device cpu --synthetic --gnn-sweep
```

This runs 30 small experiments and can take substantially longer. For a real accuracy ablation, keep split manifests, seed, preprocessing, grid, losses and checkpoint selection fixed, change one option at a time, and train for the same schedule. Then evaluate the same held-out pairs and report mean/per-pair Dice, both folding estimators when enabled, time and memory. Do not select scientific conclusions from a one-epoch smoke score.

Optional smoke `--eval-split test` requires labeled test pairs; it does not turn the Dice smoke into unlabeled inference. `--eval-pairs-json` supplies another evaluation manifest. The default validation path addresses missing test segmentations directly.

## 11. Memory controls

The main persistent graph structures scale with nodes times bounded neighbors. No dense `N×N` mask or attention tensor is reconstructed. Cross attention and non-SAGE GNNs use `--query-chunk`; the node head is inside checkpointed query blocks. GraphSAGE uses sparse mean aggregation. Node coordinates, control interpolation, SVF integration and losses remain global.

Use the profiler with the actual full-volume shape and the same options intended for training:

```bash
python profile_memory.py \
    --model votemorph_coarsetofinest_svf --device cuda \
    --shape 160 224 192 --feature-mode pyramid \
    --coarse-stride 16 --fine-stride 8 --finer-stride 4 \
    --intra-gnn gated --share-gnn --query-chunk 512
```

It runs generated full-volume images and labels through forward, configured losses, backward and the first optimizer step. `--lam-inverse` includes the second forward. Reports contain allocated/reserved memory and cumulative peaks, plus success or failure. This is more representative than estimating attention storage alone, but random image/label content and any different ablations can change the peak.

```bash
python profile_memory.py \
    --model votemorph_coarsetofinest_svf --shape 160 224 192 \
    --estimate-only
```

Estimate-only needs no PyTorch and prints sizes of individual tensors, not a predicted total training peak.

If a run exceeds memory, first reduce query chunk and Dice chunk and retain checkpointing. These do not change graph connectivity. For a new run, pyramid features, fewer base/feature channels, reduced feature input resolution, larger node strides and smaller K values can further reduce memory; those change the model or correspondence search. Inverse consistency retains another model graph, so ablate it separately if memory is tight. Disabling a loss avoids its execution. Disabling checkpointing generally increases saved activations.

B-spline interpolation is separable with replicated boundary control values. RBF is a bounded-neighbor Gaussian alternative with its own voxel-unit scale; it performs extra neighbor searches and is slower. Neither setting restores patch inference. Reducing graph resolution can reduce detail; reducing memory is not evidence of improved Dice or topology.

## 12. Complete command-line reference

The following tables are generated from the actual parsers and dataclasses in this revision. Booleans show both spellings. Defaults shown are fresh generic-run defaults; inference restores checkpoint architecture/preprocessing and synthetic smoke changes the small-network defaults described above.

### Model settings — training, smoke and profiler

| Option | Default | Meaning and valid values |
| --- | --- | --- |
| `--model` | `votemorph_svf` | One of the six model names in section 1; controls stages and displacement versus SVF. |
| `--feat-ch` | `32` | Positive graph embedding channel count; must be divisible by heads. |
| `--base-ch` | `24` | Positive first U-Net channel count; subsequent encoder widths double by level. |
| `--depth` | `4` | U-Net resolution-level count, at least 2. Not the number of registration stages. |
| `--heads` | `4` | Positive attention head count; each head uses feat_ch / heads channels. |
| `--norm` | `instance` | instance or group normalization in the feature extractor. |
| `--use-fpn` / `--no-use-fpn` | on | Multiscale fusion: decoder fusion in dense mode, top-down encoder fusion in pyramid mode. |
| `--feature-scale` | `1` | 1, 2 or 4. Internal feature-input downsampling divisor; native output grid unchanged. |
| `--fine-stride` | `4` | Positive scalar native-voxel node/control spacing for the fine level. |
| `--coarse-stride` | `8` | Native-voxel node/control spacing for the coarse stage; unused in fine-only models. |
| `--fine-k` | `64` | Positive cross-image candidate neighbor count at the fine level; capped at available nodes. |
| `--coarse-k` | `32` | Positive cross-image candidate neighbor count at the coarse level. Unused in fine-only forward. |
| `--edge-mode` | `knn` | knn or radius. Radius mode first caps candidates by the active K, then filters distance. |
| `--edge-radius` | `16.0` | Positive candidate radius, used only in radius mode; voxels by default, mm with use_mm. |
| `--use-mm` / `--no-use-mm` | off | Use physical graph coordinates and vector predictions; requires mm headers. Strides still count native voxels. |
| `--query-chunk` | `2048` | Positive number of fixed-node queries per attention block; does not change connectivity. |
| `--feature-checkpoint` / `--no-feature-checkpoint` | on | Recompute encoder plus node sampling during backward instead of retaining its internal activations. |
| `--attention-checkpoint` / `--no-attention-checkpoint` | on | Recompute cross-attention/head query blocks and enabled GNN message blocks during backward. |
| `--geometry-checkpoint` / `--no-geometry-checkpoint` | on | Recompute dense interpolation and SVF squaring intermediates during backward. |
| `--intra-k` | `32` | Fallback within-image KNN count, excluding self; used only by enabled GNNs. |
| `--interpolator` | `bspline` | bspline or rbf for converting predicted node coefficients to a native-grid field. |
| `--rbf-k` | `16` | Positive number of nearest control nodes per output voxel in RBF mode; capped at available nodes. |
| `--rbf-sigma` | `6.0` | Positive Gaussian distance scale in native voxel units for RBF mode. |
| `--svf-steps` | `7` | Integer 0 through 12 for scaling-and-squaring; used by SVF variants only. |
| `--max-node-magnitude` | `0.0` | Nonnegative componentwise head-output bound; 0 disables it. Voxel units or mm according to use_mm. |
| `--feature-mode` | `dense` | dense or pyramid. Pyramid samples encoder features directly and omits the decoder. |
| `--finer-stride` | `2` | Native-voxel node/control spacing for the third stage; unused in one/two-stage models. Active strides must strictly decrease. |
| `--finer-k` | `32` | Maximum cross-image neighbors at the third stage; capped at available nodes. |
| `--position-bias` | `linear` | none, linear or mlp geometric bias in cross-image attention. |
| `--position-hidden` | `16` | Positive hidden width for nonlinear positional bias; only used with mlp. |
| `--normalize-position` / `--no-normalize-position` | off | Divide cross-position offsets and head correspondence deltas by the stage spatial scale. |
| `--mask-attention` / `--no-mask-attention` | off | Filter moving candidates and within-image neighbors by support; weight capacity by fixed support. Does not mask the final deformation. |
| `--match-uncertainty` / `--no-match-uncertainty` | off | Append normalized entropy, spatial variance and valid-candidate fraction to the node head. |
| `--separate-heads` / `--no-separate-heads` | off | Use independent node heads for active stages. Off reuses one head. |
| `--separate-attention` / `--no-separate-attention` | off | Use independent cross-image attention modules for active stages. Off shares one. |
| `--intra-gnn` | `none` | none, sage, gated, gatv2 or edgeconv. All enabled choices use directed spatial KNN. |
| `--gnn-branches` | `both` | both, fixed or moving; controls where within-image refinement is applied. |
| `--share-gnn` / `--no-share-gnn` | off | Call the same GNN module for fixed and moving branches; stage sharing is controlled separately. |
| `--gnn-per-level` / `--no-gnn-per-level` | on | Keep stages independent. Off shares stage parameters within each configured branch group. |
| `--gnn-depth` | `2` | Positive number of layers within each GNN stack. |
| `--gnn-norm` / `--no-gnn-norm` | off | Apply LayerNorm to node features before each GNN layer. |
| `--gnn-residual-scale` | `1.0` | Nonnegative initial scalar in input + scale * refined. Zero does not skip computation. |
| `--gnn-learnable-scale` / `--no-gnn-learnable-scale` | off | Make the residual scalar trainable and unconstrained after initialization. |
| `--gnn-geometry` / `--no-gnn-geometry` | on | Use relative position and distance in gated/GATv2/EdgeConv messages. Sage uses the spatial graph only. |
| `--coarse-intra-k` | `0` | Coarse within-image K override. Zero uses intra_k; positive values replace it. |
| `--fine-intra-k` | `0` | Fine within-image K override. Zero uses intra_k; positive values replace it. |
| `--finer-intra-k` | `0` | Finer within-image K override. Zero uses intra_k; positive values replace it. |

### Loss settings — training, smoke and profiler

| Option | Default | Meaning and valid values |
| --- | --- | --- |
| `--sim-loss` | `lncc` | lncc, mse, hybrid, mi, nmi, ccre, ngf or mind. Similarity is evaluated on the final learned-warp image. See "Image similarity options" in section 7. |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha. Used only by `hybrid`. |
| `--lncc-window` | `9` | Positive odd local window length in voxels, applied along all three axes. Used only by `lncc` and `hybrid`. |
| `--lam-sim` | `1.0` | Weight of the final image-similarity loss. |
| `--lam-diff` | `0.01` | Weight of first-derivative field regularization. The brain recipe uses 30 for `votemorph_coarsetofinest_disp` and 10 for the other variants. |
| `--lam-bend` | `0.01` | Weight of second-derivative bending regularization. |
| `--lam-jac` | `0.02` | Weight of the soft Jacobian determinant penalty. |
| `--jac-margin` | `0.0` | Nonnegative determinant margin in relu(margin-detJ)^2; not a hard fold constraint. |
| `--jac-loss` | `all` | all evaluates every cumulative stage; final only the final stage. Applies to central and cell penalties. |
| `--lam-cap` | `0.005` | Weight of incoming attention-capacity overload; zero disables its computation in training. |
| `--lam-dice` | `2.0` | Segmentation-supervision weight; set 0 for an image-only training objective. Labels remain required by the training adapter. |
| `--dice-loss` | `hybrid` | coarse, fine, finer, final or hybrid. Named stages refer to their actual cumulative output; an absent selected stage is invalid when enabled. |
| `--dice-w-coarse` | `0.6` | Nonnegative coarse Dice weight; active stage weights are normalized to sum to one. |
| `--dice-w-fine` | `1.0` | Nonnegative Dice weight of the fine cumulative output; it is the middle output in three-stage models. |
| `--dice-chunk` | `4` | Positive number of foreground label channels constructed/warped per loss block. |
| `--mask-similarity` / `--no-mask-similarity` | on | Weight image-similarity loss by the fixed brain mask. Disabling does not unmask the already masked input images. |
| `--checkpoint` / `--no-checkpoint` | on | Enable loss activation recomputation, including class-block Dice. Separate from saving model files. |
| `--lam-aux-sim` | `0.0` | Mean image-similarity weight on all nonfinal cumulative stages; positive values require multiple stages. |
| `--aux-sim-scale` | `2` | Positive integer divisor for the auxiliary similarity grid; vectors are rescaled to that grid. |
| `--physical-regularization` / `--no-physical-regularization` | off | Measure diffusion/bending in physical coordinates via the fixed affine; requires millimeter headers. |
| `--lam-cell-jac` | `0.0` | Weight of the six-tetrahedron cell determinant penalty. Zero avoids its computation. |
| `--dice-w-finer` | `1.0` | Nonnegative Dice weight of the finer cumulative output in three-stage models. |
| `--lam-inverse` | `0.0` | Weight of learned forward/reverse consistency; a positive value runs a second model forward. |
| `--inverse-mode` | `displacement` | displacement penalizes composition residuals; gradient penalizes their spatial derivatives. |
| `--inverse-border` | `2` | Nonnegative additional border crop in voxels for inverse loss; must leave valid interior samples. |

### Shared data/runtime settings — training, inference and smoke

| Option | Default | Meaning and valid values |
| --- | --- | --- |
| `--root-dir` | `.` | Dataset root; no machine-specific default. |
| `--images-dir` | `imagesTr` | Training image folder relative to root, or an absolute path. |
| `--masks-dir` | `masksTr` | Training brain-mask folder; same subject basenames as images. |
| `--labels-dir` | `labelsTr` | Training segmentation folder with matching basenames. |
| `--val-images-dir` | `imagesVal` | Validation image folder for training-time validation and split=val inference. |
| `--val-masks-dir` | `masksVal` | Validation brain-mask folder. |
| `--val-labels-dir` | `labelsVal` | Validation segmentation folder; skipped with inference --without-labels. |
| `--dataset-json` | `dataset.json` | Dataset description. A relative path is resolved under root_dir. |
| `--cache-dir` | `rigid_cache` | Rigid-prealignment cache, resolved from the working directory; can be reused across models. |
| `--device` | `cuda` | cpu or one visible cuda device, e.g. cuda:0. No automatic CPU fallback. |
| `--workers` | `0` | Nonnegative DataLoader worker count. Zero loads in the main process. |
| `--threads` | `4` | Positive Torch CPU thread count; supplies the ITK thread environment default only if unset. |
| `--precision` | `auto` | auto, float32, float16 or bfloat16. CPU accepts float32/auto; CUDA auto selects supported BF16 or FP16. |
| `--progress` / `--no-progress` | on | Display training/validation batch bars and inference pair bars; tables remain visible when disabled. |
| `--progress-interval` | `1.0` | Positive finite minimum seconds between intermediate terminal redraws; redirected logs use at least 30 seconds. |

### Training-only settings

| Option | Default | Meaning and valid values |
| --- | --- | --- |
| `--train-pairs-json` | unset | Explicit training manifest; overrides selection from the dataset JSON. |
| `--val-pairs-json` | unset | Explicit validation manifest. |
| `--train-pair-source` | `registration_train` | registration_train uses the explicit JSON list; adjacent pairs consecutive subjects in the entire JSON training list. |
| `--train-ratio` | `1.0` | Fraction in (0,1], selecting a deterministic floor-sized prefix before train_limit. |
| `--train-limit` | unset | Positive exact prefix count; requesting more than available raises an error. |
| `--val-limit` | unset | Positive validation prefix count; requesting more than available raises an error. |
| `--prealign` | `rigid` | rigid or none. None requires identical moving/fixed grids. |
| `--normalization` | `none` | none, minmax, robust or zscore, applied independently within each image brain mask. |
| `--seed` | `42` | Integer from 0 through 2**32-1. Saved for preprocessing, shuffling and stochastic setup. |
| `--epochs` | `200` | Positive total epoch target, including previously completed epochs on resume. |
| `--batch-size` | `1` | Must equal 1 in the full-volume pipeline. |
| `--lr` | `0.0003` | Positive AdamW learning rate for fresh training; restored from optimizer state on resume. |
| `--weight-decay` | `1e-05` | Nonnegative AdamW weight decay for fresh training. |
| `--grad-clip` | `1.0` | Nonnegative gradient norm limit; 0 disables clipping but keeps the finite-gradient check. |
| `--val-every` | `1` | Positive validation interval in epochs; the final requested epoch is always validated. |
| `--save-every` | `10` | Periodic epoch-checkpoint interval; 0 disables periodic files, not best.pt or last.pt. |
| `--patience` | `10` | Early stopping after this many unimproved validation checks; 0 disables early stopping. |
| `--scheduler` / `--no-scheduler` | on | Enable validation-Dice ReduceLROnPlateau, factor 0.5, `--scheduler-patience 3`, cooldown 2. |
| `--resume` | unset | Path to a compatible format-3 checkpoint. Restores the experiment; requires the companion best files when referenced. |
| `--output-dir` | unset | Fresh training destination; defaults to experiments/<model>/training. Must be empty for a new run. |
| `--label-ids-json` | unset | Optional JSON integer list beginning with background 0; overrides the fallback segmentation vocabulary. |
| `--cell-metrics` / `--no-cell-metrics` | off | Calculate six-tetrahedron folding measurements in validation and optional training metrics. |
| `--train-metrics` / `--no-train-metrics` | off | Measure training Dice/folding on predictions encountered during optimization; adds evaluation overhead. |

### Inference settings beyond shared data/runtime arguments

| Option | Default | Meaning and valid values |
| --- | --- | --- |
| `--checkpoint` | required | Required compatible model checkpoint path; commonly training/best.pt. |
| `--model` | unset | Optional variant check; generic inference otherwise reads the checkpoint model. Variant wrappers enforce their own model. |
| `--split` | `val`; `test` with --test-pairs-json | val, test or train. Controls manifest selection, split folders and overlap checks. |
| `--pairs-json` | unset | Explicit ordered inference manifest instead of selecting pairs from dataset_json. |
| `--test-pairs-json` | unset | Explicit test manifest; automatically selects split=test; mutually exclusive with --pairs-json. |
| `--limit` | unset | Positive exact prefix count; unset uses all selected pairs. |
| `--output-dir` | unset | Parent for a unique run directory; defaults to experiments/<model>/inference. |
| `--without-labels` | off | Load images/masks without segmentations; suppress segmentation outputs and Dice. |
| `--allow-training-subjects` | off | Explicitly permit overlap with training subjects; does not permit validation/test overlap. |
| `--query-chunk` | unset | Optional positive attention-block override; otherwise uses the checkpoint value. |
| `--test-images-dir` | `imagesTs` | Test image folder used when split=test. |
| `--test-masks-dir` | `masksTs` | Test brain-mask folder used when split=test. |
| `--test-labels-dir` | `labelsTs` | Test segmentation folder used when split=test and labels are requested. |
| `--cell-metrics` / `--no-cell-metrics` | unset | Unset inherits checkpoint evaluation setting; explicit positive/negative forms override it. |

### Smoke settings beyond shared model, loss and data/runtime arguments

| Option | Default | Meaning and valid values |
| --- | --- | --- |
| `--model` | `votemorph_svf` | One of the six model names, or all. The generic all-model shell sets all. |
| `--train-pairs-json` | unset | Manifest with at least 3 training pairs; the first 3 are used. |
| `--val-pairs-json` | unset | Manifest with at least 2 validation pairs; the first 2 are used. |
| `--eval-pairs-json` | unset | Optional manifest with at least 2 labeled inference pairs. Validation defaults to val_pairs_json when supplied, otherwise the JSON validation list. |
| `--eval-split` | `val` | val or test. Test additionally requires validation/test subject separation and test labels. |
| `--train-pair-source` | `registration_train` | adjacent or registration_train, as for training. |
| `--prealign` | `rigid` | rigid or none. Synthetic mode changes the default to none unless explicitly specified. |
| `--normalization` | `none` | none, minmax, robust or zscore. |
| `--seed` | `42` | Seed forwarded to the one-epoch training run. |
| `--output-dir` | `experiments/votemorph_smoke` | Parent for a unique smoke session containing per-model runs and exact manifests. |
| `--synthetic` | off | Generate 24x28x24 volumes and use the small-network defaults from section 10. |
| `--test-images-dir` | `imagesTs` | Test image folder when eval_split=test. |
| `--test-masks-dir` | `masksTs` | Test brain-mask folder when eval_split=test. |
| `--test-labels-dir` | `labelsTs` | Optional test segmentation folder when eval_split=test; labels are required by the smoke assertions. |
| `--gnn-sweep` | off | Run selected models for all five GNN choices; all models plus this flag means 30 runs. |
| `--label-ids-json` | unset | Optional JSON integer list beginning with background 0; overrides the fallback segmentation vocabulary. |
| `--cell-metrics` / `--no-cell-metrics` | off | Calculate six-tetrahedron folding measurements in validation and optional training metrics. |
| `--train-metrics` / `--no-train-metrics` | off | Measure training Dice/folding on predictions encountered during optimization; adds evaluation overhead. |

### Profiler settings beyond model and loss arguments

| Option | Default | Meaning and valid values |
| --- | --- | --- |
| `--model` | `votemorph_svf` | One of the six model names; there is no all option. |
| `--shape` | `160 224 192` | Three integer dimensions, each at least 2, for generated input tensors. Does not change the real dataset. |
| `--device` | `cuda` | cpu or a single cuda device. |
| `--precision` | `auto` | auto, float32, float16 or bfloat16 with the same runtime rules as training. |
| `--threads` | `4` | Positive CPU thread count. |
| `--num-classes` | `36` | At least 2; class count for randomly generated profiling labels only. |
| `--output-dir` | `experiments/memory_profiles` | Parent for a unique model-prefixed memory-profile directory. |
| `--estimate-only` | off | Print individual tensor estimates without Torch execution or a report directory. |

### Pair-generation settings

The standalone script uses only Python's standard library and accepts these arguments. `create_registration_pairs(...)` exposes matching underscore-named Python parameters and returns generated lists, subject groups and file paths.

| Option | Default | Meaning |
| --- | --- | --- |
| `--input-json` | required | Source JSON containing a `training` list with image paths |
| `--output-dir` | required | Directory for the three generated JSON files |
| `--train-ratio` | 0.8 | Fraction strictly between 0 and 1 for the image split and random pair-count allocation |
| `--mode` | adjacent | `adjacent` or `random` pairing within each split |
| `--pairs-num` | unset | Required total pair count in random mode; omit in adjacent mode |
| `--seed` | 42 | Nonnegative local random seed |
| `--shuffle-subjects` | off | Shuffle images before splitting; otherwise preserve source order |
| `--overwrite` | off | Replace existing output manifests |

The reevaluator accepts required `--inference-dir` and optional `--cell-metrics` / `--no-cell-metrics`. All parsers provide `--help`. There is no YAML configuration loader, runtime patch-size flag, dynamic feature-space graph switch, or inference-time architecture replacement hidden behind these options.

## 13. Module map and extension points

| Module | Responsibility |
| --- | --- |
| `configuration_data.py` | Validated model/loss dataclasses, six variants, checkpoint revision |
| `votemorph_cli.py` | Dataset-neutral training and inference parsers |
| `pair_selection.py` | Plain-list/keyed manifests, selection order, exact limits, overlap and file checks |
| `create_registration_pairs.py` | Subject-disjoint adjacent/random generation from a training image list; three JSON outputs |
| `registration_data.py` | Native geometry, custom label table, normalization, optional rigid cache and full-volume adapter |
| `data/datasets.py` | Independent `RegistrationDataset` and `LabeledRegistrationDataset` classes with the existing basename/folder contract |
| `data/trans.py` | Existing index-aware image/label transformation and fallback segmentation vocabulary |
| `data/utils_dataset.py`, `pair_utils.py` | Generic description and pair helpers |
| `model/votemorph_base.py` | Stage orchestration, feature sampling, GNN sharing, correspondence and global field composition |
| `model/votemorph_*.py` | Six concrete variant declarations |
| `model/unet_model.py` | Dense U-Net/FPN and direct encoder-pyramid feature modes |
| `model/intraGraph_model.py` | Four within-image GNN operators and residual stack |
| `model/utils_edges.py` | Spatial neighbors, bounded cache, batch-offset gather and safe masked softmax |
| `model/bipartiteAttentionQKV_model.py` | Sparse correspondence attention, position bias, confidence inputs and capacity accumulation |
| `model/displacementHead_model.py` | Near-zero-initialized node vector head and optional component bound |
| `model/utils.py` | Sampling, B-spline/RBF interpolation, warping, integration and differentiable geometry |
| `model/losses.py` | Similarity, stage Dice, derivative/Jacobian/cell/inverse losses |
| `cell_geometry.py` | Shared six-tetrahedron orientation and corner definitions |
| `registration_common.py` | Runtime, autocast, loaders, validation, epoch tables and checkpoint/RNG utilities |
| `console_reporting.py` | Standard-library training/inference setup tables, progress bars and final inference/label summaries |
| `training.py`, `inference.py` | Full training and inference execution |
| `evaluation.py`, `evaluation_metrics.py` | Original-image resampling, physical exports and metrics |
| `evaluate_votemorph.py` | Model-free saved-output reevaluation |
| `smoke_test.py`, `synthetic_data.py` | Real/synthetic pipeline checks and small generated dataset |
| `profile_memory.py` | Complete-step memory measurement and tensor estimates |
| `tests/` | Numerical, geometry, graph-gradient, pipeline, label and resume checks |

The data-folder names and helper interfaces were made generic; the image/mask/label loading contract is preserved. The earlier dataset-named class imports are no longer supported. `brain_regTraining_dataset.py` remains a small compatibility export for the full-volume adapter, not a patch dataset.

To add another GNN, implement its bounded-neighbor messages in `intraGraph_model.py`, add its name to configuration validation and extend output/gradient/chunking tests. Preserve the fixed/moving branch-sharing lookup rather than creating separate untracked modules. To change an architectural default, start a new experiment and document it; never disguise an incompatible checkpoint as this revision.

## 14. Verification

The tests in `tests/` cover affine Jacobians, pull axes and composition, label metrics, pair boundaries, cell folding, sparse against dense attention and its gradients, the six model variants, optional losses, checkpoint reload and resume, and unlabeled inference. Run them from the project directory:

```bash
python -m unittest discover -s tests -v
```

## 15. Method references

GATv2-form dynamic scoring is based on [How Attentive are Graph Attention Networks?](https://arxiv.org/abs/2105.14491). EdgeConv's central/neighbor-difference messages follow [Dynamic Graph CNN for Learning on Point Clouds](https://arxiv.org/abs/1801.07829), with the fixed spatial graph adaptation described above. Gradient inverse consistency is motivated by [GradICON](https://arxiv.org/abs/2206.05897); the finite-grid implementation here has the limitations stated in section 7. The distinction between central-difference folding estimates and stronger discrete criteria is discussed in [On Finite Difference Jacobian Computation in Deformable Image Registration](https://arxiv.org/abs/2212.06060). These references motivate optional components; they do not establish empirical gains for this VoteMorph implementation.
