# Creating registration pair manifests

`create_registration_pairs.py` is a standalone Python 3.10+ script and importable function. It uses only the standard library; it does not require PyTorch, ANTs or NIfTI packages. It reads the `training` list in an input JSON and writes three files under a supplied output directory.

## Input and outputs

Input entries have an `image` path; `label` and `mask` may remain in the input but are not used to choose pairs:

```json
{
  "training": [
    {"image": "./imagesTr/subject_001.nii.gz", "label": "./labelsTr/subject_001.nii.gz", "mask": "./masksTr/subject_001.nii.gz"},
    {"image": "./imagesTr/subject_002.nii.gz", "label": "./labelsTr/subject_002.nii.gz", "mask": "./masksTr/subject_002.nii.gz"}
  ]
}
```

This two-entry illustration is not enough for two nonempty, subject-disjoint splits. A complete ten-image example and generated outputs are in `examples/pair_generation/`.

| Output | JSON contents |
| --- | --- |
| `registration_pairs.json` | `{"registration_train": [...], "registration_val": [...]}` |
| `registration_train.json` | `{"registration_train": [...]}` |
| `registration_val.json` | `{"registration_val": [...]}` |

Each pair contains only filenames, for example `{"fixed": "subject_001.nii.gz", "moving": "subject_002.nii.gz"}`. Input image paths are reduced to basenames; their directory prefixes are not written into the pair JSON. Duplicate basenames are rejected even when their original directories differ. The source JSON is not changed. Existing outputs require `--overwrite` or `overwrite=True` to replace them.

## Split and pairing rules

Subjects are split **before** pairs are constructed. With N unique images, training receives `floor(N * train_ratio)` images and validation receives the remainder. Each split must contain at least two images, so at least four images are required overall. A ratio that leaves fewer than two images in either split raises an error. The same image cannot appear in both splits.

By default, the first images in JSON order form the training split, and the rest form validation. Add `--shuffle-subjects` for a seeded shuffle before splitting. This choice is independent of adjacent versus random pairing. Only the supplied `training` list participates; existing registration lists elsewhere in the input are not merged into the new split.

**Adjacent mode:** pair consecutive subjects separately within each split. For training subjects A, B, C, D, the pairs are `(A,B)`, `(B,C)`, `(C,D)`. The first item is fixed. There is no pair across the train/validation boundary. The pair counts are `n_train - 1` and `n_val - 1`, so the pair-count ratio may differ slightly from the subject split ratio. Do not pass `pairs_num` in this mode.

**Random mode:** `pairs_num` is the total number of pairs across both splits. Training receives `floor(pairs_num * train_ratio)` pairs, validation the remainder. Each count must be at least one and fit within the corresponding subject group's capacity. With n images, at most `n * (n - 1)` unique ordered pairs exist. `(A,B)` and `(B,A)` are different pairs; repeated ordered pairs and `(A,A)` are prohibited. Sampling uses compact pair indices instead of constructing the entire list of possible pairs.

Random generation is reproducible for the same input order, arguments and seed. It uses its own random-number generator and does not change Python's global random state. A capacity error never silently shrinks a split or borrows subjects from the other split.

For ten images and `train_ratio=0.6`:

| Mode | Training images | Validation images | Training pairs | Validation pairs |
| --- | --- | --- | --- | --- |
| Adjacent | 6 | 4 | 5 | 3 |
| Random, `pairs_num=10` | 6 | 4 | 6 | 4 |

With only the four-image list illustrated in the request, `train_ratio=0.5` gives two images per split. Adjacent mode then produces one training pair and one validation pair. A ratio of 0.8 would leave only one validation image and is rejected.

## Command-line usage

Adjacent pairing:

```bash
python create_registration_pairs.py \
    --input-json /path/to/dataset.json \
    --output-dir /path/to/pairs/adjacent \
    --train-ratio 0.8 --mode adjacent
```

Random pairing:

```bash
python create_registration_pairs.py \
    --input-json /path/to/dataset.json \
    --output-dir /path/to/pairs/random \
    --train-ratio 0.8 --mode random --pairs-num 1000 \
    --seed 42 --shuffle-subjects
```

The random example requires enough images in each split to support 800 training pairs and 200 validation pairs. The script prints the image/pair counts and paths to all three output files.

## Function usage

```python
from create_registration_pairs import create_registration_pairs

result = create_registration_pairs(
    input_json="/path/to/dataset.json",
    output_dir="/path/to/pairs",
    train_ratio=0.8,
    mode="random",
    pairs_num=1000,
    seed=42,
    shuffle_subjects=True,
)

training_pairs = result["registration_train"]
validation_pairs = result["registration_val"]
training_images = result["subjects"]["train"]
validation_images = result["subjects"]["val"]
combined_path = result["files"]["combined"]
```

To generate adjacent pairs instead, set `mode="adjacent"` and omit `pairs_num`. Set `overwrite=True` only when replacing the three existing output manifests is intended.

## Integrate with VoteMorph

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

The updated project already contains the script. The combined JSON is compatible with the existing `--dataset-json` path, including the earlier VoteMorph revision:

```bash
python train_votemorph_coarsetofinest_svf.py \
    --root-dir /path/to/data \
    --dataset-json /path/to/pairs/registration_pairs.json \
    --prealign none --device cuda --lam-diff 10 \
    --output-dir experiments/generated_pairs/training
```

Use any of the six model entry points. Keep the usual image, mask and label directory flags when the defaults differ from your folders. Pair generation does not prealign, normalize, open or copy images; training performs its existing file and geometry checks.

The revised `pair_selection.py` also accepts the two single-key files through the explicit manifest arguments while retaining support for previous plain-list files:

```bash
python train_votemorph_coarsetofinest_svf.py \
    --root-dir /path/to/data \
    --train-pairs-json /path/to/pairs/registration_train.json \
    --val-pairs-json /path/to/pairs/registration_val.json \
    --prealign none --device cuda --lam-diff 10 \
    --output-dir experiments/generated_explicit_pairs/training
```

`--train-ratio` in the **training program** is an existing pair-subsampling option, not the subject-splitting option in this generator. Leave it at 1.0 when training on every generated training pair; do not apply 0.8 again unless another reduction is intended.

For inference on the generated validation pairs:

```bash
python infer_votemorph_coarsetofinest_svf.py \
    --checkpoint experiments/generated_pairs/training/best.pt \
    --pairs-json /path/to/pairs/registration_val.json \
    --split val --device cuda
```

No test split or test labels are needed. For the full smoke pipeline:

```bash
bash run_all_smoke_tests.sh \
    --root-dir /path/to/data \
    --train-pairs-json /path/to/pairs/registration_train.json \
    --val-pairs-json /path/to/pairs/registration_val.json \
    --prealign none --device cuda
```

Smoke testing requires at least three training pairs and two validation pairs. In adjacent mode, that means at least four training images and three validation images. The four-image illustration can generate valid manifests but is too small for those smoke counts.

If using the standalone generator with an older project, the combined `--dataset-json` route avoids any manifest-reader modification in the prior VoteMorph code. Other model projects can load the selected list with `json.load(handle)["registration_train"]` or `["registration_val"]` and pass it to their existing dataset classes; their CLI flags may differ.

## Local examples and tests

From the project directory, using a new output folder:

```bash
python create_registration_pairs.py \
    --input-json examples/pair_generation/training_images.json \
    --output-dir /tmp/votemorph_pair_example \
    --mode random --train-ratio 0.6 --pairs-num 10 --seed 42

python -m unittest discover -s tests -p test_pair_generation.py -v
```

The ten focused tests cover split isolation, adjacency order, exact random counts, uniqueness, reproducibility, full-capacity pair sampling, malformed inputs, overwrite protection, decimal split boundaries, basename extraction in both modes and loading all three output formats through VoteMorph.

Six additional folder-selection tests cover separate defaults, explicit relative/absolute overrides, missing split files, smoke argument forwarding and unlabeled test preflight. They run with the standard library and do not require imaging packages.
