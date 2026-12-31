# VoteMorph research code

Full-volume registration with six displacement/SVF variants and optional feature, graph, correspondence, and loss ablations. This folder holds the code that produced the results of the paper; the installable package is in `src/votemorph` at the top of the repository. The commands that reproduce the paper are in [`docs/reproduce.md`](../../docs/reproduce.md).

- [FULL_DOCUMENTATION.md](FULL_DOCUMENTATION.md): every setting.
- [EXPERIMENTS.md](EXPERIMENTS.md): the presets of `run_experiments.py`.
- [PARAMETERS.md](PARAMETERS.md): every command-line option, regenerated from the code by `write_parameters_doc.py`.
- [docs/REGULARIZATION_AND_METRICS.md](docs/REGULARIZATION_AND_METRICS.md): loss terms and evaluation metrics.
- [`../task_recipes/README.md`](../task_recipes/README.md): the recipes that run VoteMorph and the baselines on each dataset. Every run is tested on `best.pt`, the epoch with the best validation score.

## Models

| Suffix | Stages |
| --- | --- |
| `disp`, `svf` | Fine |
| `coarsetofine_disp`, `coarsetofine_svf` | Coarse, fine |
| `coarsetofinest_disp`, `coarsetofinest_svf` | Coarse, fine, finer |

Every suffix has `train_votemorph_SUFFIX.py`, `infer_votemorph_SUFFIX.py`, `run_train_votemorph_SUFFIX.sh`, `run_test_votemorph_SUFFIX.sh` and `run_smoke_test_votemorph_SUFFIX.sh`. There is no patch stitching or distributed training.

## Install and smoke-test

Use Python 3.10+ with a PyTorch build appropriate for the target device:

```bash
python -m pip install -r requirements-registration.txt
bash run_all_smoke_tests.sh --device cpu --synthetic
```

For optional ANTs rigid registration, also install `requirements-rigid.txt`. Already aligned pairs use `--prealign none` and need no ANTs installation. Within each such pair, moving and fixed must have identical shapes and affines.

For real-data smoke tests:

```bash
bash run_all_smoke_tests.sh --device cuda --root-dir /path/to/data --dataset-json dataset.json --prealign none
```

Each smoke uses **3 training pairs, 2 validation pairs, 1 epoch, checkpoint reload and inference on 2 validation pairs**, followed by saved-output reevaluation. Test labels are not required. Synthetic mode uses small volumes and a small network; real-data mode uses full native volumes.

```bash
bash run_smoke_test_votemorph_coarsetofinest_svf.sh --device cuda --root-dir /path/to/data --prealign none --feature-mode pyramid --intra-gnn gated --share-gnn
bash run_ablation_smoke_tests.sh --device cuda
```

The ablation smoke sweeps all five GNN choices on a small three-stage SVF model while exercising the new optional features and losses. It is an integration check, not an accuracy benchmark.

## Generate pairs from an image list

Use the included standard-library script to split images before pairing them:

```bash
python create_registration_pairs.py --input-json /path/to/dataset.json --output-dir /path/to/pairs --train-ratio 0.8 --mode adjacent
```

Random mode accepts a total `--pairs-num` and optional `--shuffle-subjects`. The script writes combined, training-only and validation-only keyed JSON files. The revised manifest reader accepts them directly. See [PAIR_GENERATION.md](PAIR_GENERATION.md) for the function API and integration commands; runnable input/output examples are under `examples/pair_generation/`.

## Data and training

Pair dictionaries contain only `fixed` and `moving` filenames. Image, brain mask and segmentation use the same filename in their respective split folders.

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


Training reads `registration_train` from `dataset.json`; validation reads `registration_val`. Explicit `--train-pairs-json` and `--val-pairs-json` override those lists. Splits are checked for subject overlap. There is no built-in subject cutoff. Supply `--label-ids-json` when your label vocabulary differs from the fallback table in `data/trans.py`.

```bash
bash run_train_votemorph_coarsetofinest_svf.sh --root-dir /path/to/data --prealign none --device cuda --coarse-stride 16 --fine-stride 8 --finer-stride 4 --coarse-k 16 --fine-k 32 --finer-k 16 --feature-mode pyramid --intra-gnn gated --share-gnn --gnn-norm --gnn-residual-scale 0.1 --query-chunk 512 --train-metrics --cell-metrics --epochs 200 --output-dir experiments/shared_gated/training
```

Training starts with a wrapped configuration table showing epoch range, pair counts, grid, device, GNN/stages, optimizer and data folders. Separate training and validation bars show epoch X/Y, completed batches, elapsed time, ETA and running metrics. No additional packages are needed. Use `--no-progress` to hide bars or `--progress-interval 2` to reduce terminal refresh frequency. Redirected output uses periodic newline updates.

Epoch tables show training/validation loss components, optional training Dice/folding, validation Dice/folding, learning rate, time and memory. New training directories must be empty. `best.pt` follows the validation score.

## Main ablation switches

| Improvement | Enable/select | Disable/baseline |
| --- | --- | --- |
| Within-image GNN | `--intra-gnn sage`, `gated`, `gatv2`, or `edgeconv` | `--intra-gnn none` |
| Shared fixed/moving GNN at each stage | `--share-gnn --gnn-per-level` | `--no-share-gnn` |
| Geometric GNN messages | `--gnn-geometry` | `--no-gnn-geometry` |
| GNN normalization/residual strength | `--gnn-norm --gnn-residual-scale 0.1` | `--no-gnn-norm`; scale default 1 |
| Direct encoder-pyramid features | `--feature-mode pyramid` | `--feature-mode dense` |
| Nonlinear normalized position bias | `--position-bias mlp --normalize-position` | `--position-bias linear --no-normalize-position`; `none` removes bias |
| Brain-support correspondence masking | `--mask-attention` | `--no-mask-attention` |
| Correspondence confidence inputs | `--match-uncertainty` | `--no-match-uncertainty` |
| Independent stage heads/attention | `--separate-heads --separate-attention` | Negative boolean forms |
| Auxiliary stage similarity | `--lam-aux-sim 0.25` | `--lam-aux-sim 0` |
| Cell folding penalty/metrics | `--lam-cell-jac 0.01 --cell-metrics` | Weight 0 and `--no-cell-metrics` |
| Physical derivative regularization | `--physical-regularization` | `--no-physical-regularization` |
| Inverse consistency | `--lam-inverse 0.01 --inverse-mode displacement` or `gradient` | `--lam-inverse 0` |
| Rigid preparation | `--prealign rigid` | `--prealign none` |

Active stage strides and cross-image K values are independent. `--coarse-intra-k`, `--fine-intra-k` and `--finer-intra-k` optionally override the shared `--intra-k`. GNNs all use a fixed directed spatial graph; EdgeConv does not construct a feature-space graph.

## Inference

```bash
bash run_test_votemorph_coarsetofinest_svf.sh --device cuda --checkpoint experiments/shared_gated/training/best.pt --split val --limit 2 --cell-metrics
```

Architecture, label mapping, normalization, prealignment and unspecified data paths are restored from the checkpoint. Inference registers moving to fixed once, exports images/labels and explicitly described voxel/physical fields, and writes CSV/JSON results. `--without-labels --split test` supports unlabeled data; Dice is then unavailable.

For a separate test-pair JSON, all six inference scripts and test launchers accept `--test-pairs-json`, which selects the test split automatically:

```bash
python infer_votemorph_coarsetofinest_svf.py \
    --checkpoint experiments/shared_gated/training/best.pt \
    --root-dir /path/to/data --test-pairs-json /path/to/registration_test.json \
    --device cuda --output-dir experiments/test_inference
```

The file contains a `registration_test` list (or a plain pair list). Images, masks and labels default to `imagesTs`, `masksTs` and `labelsTs`. When segmentation labels are unavailable, add `--without-labels`: labels are not read, segmentation outputs are skipped and Dice is null. Images and brain masks are still required. Warped images, fields, image-similarity/folding measurements and timing are produced in either mode. Labeled evaluation requires labels for both subjects and uses the checkpoint label mapping. The older `--pairs-json FILE --split test` syntax also works.

Inference prints a configuration table and a pair progress bar by default. At completion, it displays overall results with mean/std and valid-pair counts, plus per-label Dice when segmentations are enabled. Without labels, Dice is marked as not evaluated. The final display is also saved to `console_results.txt`. Use `--no-progress` for tables only or `--progress-interval 2` to reduce terminal redraws; these settings are forwarded by smoke scripts.

## Figure data export

`export_figure_data.py` writes the data of the paper's multi-level and attention figures for one pair: slices of the images, labels, the field and warped image after every level, and the attention of one node per level with the attention-entropy map. It takes the inference options and restores the data settings from the checkpoint:

```bash
python export_figure_data.py --checkpoint experiments/OASIS/votemorph/votemorph_coarsetofinest_svf/unsupervised/training/best.pt \
    --root-dir /path/to/OASIS_VoteMorph --test-pairs-json /path/to/OASIS_VoteMorph/registration_test.json \
    --pair 3 --device cuda:0
```

It writes `figure_export.npz` next to the checkpoint's `training/` folder, next to the run. `--axis` and `--slice` choose the slice (default: axis 1, the coarsest lattice plane nearest the middle), `--node ROW COL` the node shown (default: the lowest-entropy node inside the mask), `--output` another file. The model code is unchanged: attention is recorded by wrapping the loaded attention module, so the prediction is the inference prediction.

## Verification and memory

```bash
python -m unittest discover -s tests -v
python profile_memory.py --model votemorph_coarsetofinest_svf --device cuda --shape 160 224 192 --feature-mode pyramid --coarse-stride 16 --fine-stride 8 --finer-stride 4 --query-chunk 512
```

The cell metric is a six-tetrahedron diagnostic, not a general injectivity certificate.

Checkpoint format is **3**.
