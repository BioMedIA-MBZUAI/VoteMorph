# Baseline registration: training, testing and parameter reference

This package exposes the supplied baseline architectures and named variants, with isolated training/testing directories and efficiency reports. Learned models train with a maximum of 200 epochs, validation every epoch, early-stopping patience 5, automatic checkpoint resume and testing with their own best checkpoint. All methods use the updated VoteMorph metric implementation.

## Index

- [Models and entry points](#models-and-entry-points)
- [Variant selection and efficiency](#variant-selection-and-efficiency)
- [Installation](#installation)
- [Dataset layout and pair selection](#dataset-layout-and-pair-selection)
- [Run the full baseline campaign](#run-the-full-baseline-campaign)
- [Individual training and testing commands](#individual-training-and-testing-commands)
- [Resume and early stopping](#resume-and-early-stopping)
- [Smoke tests](#smoke-tests)
- [Losses, preprocessing and model geometry](#losses-preprocessing-and-model-geometry)
  - [Image similarity options](#image-similarity-options)
- [Evaluation metrics and saved results](#evaluation-metrics-and-saved-results)
- [All parameter defaults](#all-parameter-defaults)
- [Model configuration sources](#model-configuration-sources)
- [Changes and verification](#changes-and-verification)

## Models and entry points

`Baseline_Comparison/` contains sixteen project directories and the campaign launcher. The older Bayesian TransMorph files are included as a separate baseline. There are **35 distinct learned variants and 4 conventional methods**; VoxelMorph is an alias for VxmDense_2. The launcher's default selection retains the original 12 learned models and 4 conventional methods; the task recipes (`task_recipes/`) additionally run UTSRMorph, OTMorph, GroupMorph and ModeTv2 (B30, B33, B34, B35), and TransMatch (B39), from their official code, and GMF (B40) and implemented from its paper because no code is released (see `<project>/README_<NAME>.md`).

| ID | Model | Project folder | Training entry point | Testing entry point |
| --- | --- | --- | --- | --- |
| B01 | [VoxelMorph](#b01-voxelmorph) | `VoxelMorph` | `train_vxm.py` | `infer.py` |
| B02 | [VxmDense_1](#b02-vxmdense_1) | `VoxelMorph` | `train_VxmDense_1.py` | `infer_VxmDense_1.py` |
| B03 | [VxmDense_2](#b03-vxmdense_2) | `VoxelMorph` | `train_VxmDense_2.py` | `infer_VxmDense_2.py` |
| B04 | [VxmDensex2](#b04-vxmdensex2) | `VoxelMorph` | `train_VxmDensex2.py` | `infer_VxmDensex2.py` |
| B05 | [VxmDense_huge](#b05-vxmdense_huge) | `VoxelMorph` | `train_VxmDense_huge.py` | `infer_VxmDense_huge.py` |
| B06 | [VoxelMorph-diff](#b06-voxelmorph-diff) | `VoxelMorph-diff` | `train_vxm_diff.py` | `infer.py` |
| B07 | [CycleMorph](#b07-cyclemorph) | `CycleMorph` | `train_CycleMorph.py` | `infer.py` |
| B08 | [MIDIR](#b08-midir) | `MIDIR` | `train_MIDIR.py` | `infer.py` |
| B10 | [PVT](#b10-pvt) | `Baseline_Transformers` | `train_PVT.py` | `infer_PVT.py` |
| B11 | [ViTVNet](#b11-vitvnet) | `Baseline_Transformers` | `train_ViTVNet.py` | `infer_ViTVNet.py` |
| B12 | [nnFormer](#b12-nnformer) | `Baseline_Transformers` | `train_nnFormer.py` | `infer_nnFormer.py` |
| B13 | [TransMorph](#b13-transmorph) | `TransMorph` | `train_TransMorph.py` | `infer_TransMorph.py` |
| B14 | [TransMorph-No-Conv-Skip](#b14-transmorph-no-conv-skip) | `TransMorph` | `train_TransMorph-No-Conv-Skip.py` | `infer_TransMorph-No-Conv-Skip.py` |
| B15 | [TransMorph-No-Trans-Skip](#b15-transmorph-no-trans-skip) | `TransMorph` | `train_TransMorph-No-Trans-Skip.py` | `infer_TransMorph-No-Trans-Skip.py` |
| B16 | [TransMorph-No-Skip](#b16-transmorph-no-skip) | `TransMorph` | `train_TransMorph-No-Skip.py` | `infer_TransMorph-No-Skip.py` |
| B17 | [TransMorph-Lrn](#b17-transmorph-lrn) | `TransMorph` | `train_TransMorph-Lrn.py` | `infer_TransMorph-Lrn.py` |
| B18 | [TransMorph-Sin](#b18-transmorph-sin) | `TransMorph` | `train_TransMorph-Sin.py` | `infer_TransMorph-Sin.py` |
| B19 | [TransMorph-No-RelPosEmbed](#b19-transmorph-no-relposembed) | `TransMorph` | `train_TransMorph-No-RelPosEmbed.py` | `infer_TransMorph-No-RelPosEmbed.py` |
| B20 | [TransMorph-Large](#b20-transmorph-large) | `TransMorph` | `train_TransMorph-Large.py` | `infer_TransMorph-Large.py` |
| B21 | [TransMorph-Small](#b21-transmorph-small) | `TransMorph` | `train_TransMorph-Small.py` | `infer_TransMorph-Small.py` |
| B22 | [TransMorph-Tiny](#b22-transmorph-tiny) | `TransMorph` | `train_TransMorph-Tiny.py` | `infer_TransMorph-Tiny.py` |
| B23 | [TransMorph_diff](#b23-transmorph_diff) | `TransMorph` | `train_TransMorph_diff.py` | `infer_TransMorph_diff.py` |
| B24 | [TransMorph_bspl](#b24-transmorph_bspl) | `TransMorph` | `train_TransMorph_bspl.py` | `infer_TransMorph_bspl.py` |
| B25 | [TransMorph_Bayes](#b25-transmorph_bayes) | `TransMorph` | `train_TransMorph_Bayes.py` | `infer_TransMorph_Bayes.py` |
| B26 | [NiftyReg](#b26-niftyreg) | `NiftyReg` | No dataset-level training | `infer_NiftyReg.py` |
| B27 | [SyN](#b27-syn) | `SyN` | No dataset-level training | `infer_SyN.py` |
| B28 | [LDDMM](#b28-lddmm) | `LDDMM` | No dataset-level training | `infer_LDDMM.py` |
| B29 | [deedsBCV](#b29-deedsbcv) | `deedsBCV` | No dataset-level training | `infer_deedsBCV.py` |
| B30 | [UTSRMorph](#b30-utsrmorph) | `UTSRMorph` | `train_UTSRMorph.py` | `infer_UTSRMorph.py` |
| B31 | [UTSRMorph-Small](#b31-utsrmorph-small) | `UTSRMorph` | `train_UTSRMorph-Small.py` | `infer_UTSRMorph-Small.py` |
| B32 | [UTSRMorph-Large](#b32-utsrmorph-large) | `UTSRMorph` | `train_UTSRMorph-Large.py` | `infer_UTSRMorph-Large.py` |
| B33 | [OTMorph](#b33-otmorph) | `OTMorph` | `train_OTMorph.py` | `infer_OTMorph.py` |
| B34 | [GroupMorph](#b34-groupmorph) | `GroupMorph` | `train_GroupMorph.py` | `infer_GroupMorph.py` |
| B35 | [ModeTv2](#b35-modetv2) | `ModeTv2` | `train_ModeTv2.py` | `infer_ModeTv2.py` |
| B36 | [ModeTv2-Large](#b36-modetv2-large) | `ModeTv2` | `train_ModeTv2-Large.py` | `infer_ModeTv2-Large.py` |
| B37 | [ModeTv2-diff](#b37-modetv2-diff) | `ModeTv2` | `train_ModeTv2-diff.py` | `infer_ModeTv2-diff.py` |
| B38 | [ModeTv2-diff-Large](#b38-modetv2-diff-large) | `ModeTv2` | `train_ModeTv2-diff-Large.py` | `infer_ModeTv2-diff-Large.py` |
| B39 | [TransMatch](#b39-transmatch) | `TransMatch` | `train_TransMatch.py` | `infer_TransMatch.py` |
| B40 | [GMF](#b40-gmf) | `GMF` | `train_GMF.py` | `infer_GMF.py` |

Conventional methods optimize a transformation independently for each pair. They have per-pair optimization iterations, but no training epochs, validation-based patience or best-model checkpoint.

## Variant selection and efficiency

Every supplied dense VoxelMorph class, every TransMorph CONFIGS entry and the UTSRMorph and ModeTv2 configurations are selectable. Read [Model variants and efficiency measurements](VARIANTS_AND_PROFILING.md) for the full variant list, direct commands, isolated folders, GMACs, GPU-memory/timing definitions, standalone checkpoint profiling and report collection.

Use `--models VxmDensex2 TransMorph-Tiny` in the campaign, or `--variant VxmDensex2` / `--variant TransMorph-Tiny` in the respective generic training entry. `--all-variants` runs all 37 distinct models/methods once (33 learned, 4 conventional). Each has its own training and testing directory. Inference restores the exact variant from its checkpoint.

## Installation

Use Python 3.10 or newer with the CUDA-enabled PyTorch installation appropriate for your machine. The code keeps model computation in float32. Existing model dependencies are retained; shared preprocessing also uses NiBabel, SciPy and filelock.

From the selected project folder:

```bash
python -m pip install -r requirements-baseline.txt
```

For `--prealign rigid`, and for SyN/deedsBCV/LDDMM backend conversion, also install ANTsPy:

```bash
python -m pip install -r requirements-rigid.txt
```

NiftyReg and deedsBCV require their separately compiled executables. The scripts do not install or rebuild them. Set their executable directories, or use the corresponding CLI arguments:

```bash
export NIFTYREG_BIN="$HOME/software/niftyreg-install-cuda/bin"
export DEEDS_BIN="$HOME/software/deedsBCV"
```

NiftyReg uses `reg_f3d` and `reg_transform`. CUDA selection is controlled by `--platform 1 --gpu-id 0`; use `--platform 0` for its CPU backend. `--device` controls learned models and torch_lddmm. SyN and deedsBCV remain CPU methods even when a shared campaign command contains `--device cuda`. Optional rigid preprocessing uses ANTs on CPU for every method.

The supplied `torch_lddmm.py` implementation is retained. Its existing FFT compatibility functions are isolated in `lddmm_compat.py`. `setuptools` supplies compatibility for its legacy `distutils` import on newer Python installations.

Use these updated projects in a separate extracted directory from actively running experiments. Your VoteMorph project and its running training processes are not modified by this package.

## Dataset layout and pair selection

Each fixed/moving value is treated as a filename. Image, brain-mask and segmentation files for a subject must share that filename. Folder selection is explicit:

| Split | Pair key | Images | Brain masks | Segmentation labels |
| --- | --- | --- | --- | --- |
| Training | `registration_train` | `imagesTr` | `masksTr` | `labelsTr` |
| Validation | `registration_val` | `imagesVal` | `masksVal` | `labelsVal` |
| Testing | `registration_test` | `imagesTs` | `masksTs` | `labelsTs` |

All folders are relative to `--root-dir`, unless an absolute folder path is supplied. Override validation folders with `--val-images-dir`, `--val-masks-dir`, `--val-labels-dir`; use the corresponding `--test-*` options for testing. Validation does not fall back to the training folders.

Example `registration_train.json`:

```json
{"registration_train": [{"fixed": "subject_001.nii.gz", "moving": "subject_002.nii.gz"}]}
```

Use the analogous key for validation/test JSONs. A plain list of pair dictionaries is also accepted. Explicit pair JSON paths are relative to the current working directory; the fallback `--dataset-json dataset.json` is resolved relative to the dataset root. No new random pairs or automatic split are generated. Ratios and limits retain the first pairs in manifest order.

Training and validation must have disjoint subject filenames. Test subjects are also checked against both training and validation subjects. To infer on validation data for a diagnostic check, use `--split val`; the smoke tests do this automatically. Self-pairs, duplicate ordered pairs, missing files and unknown segmentation IDs raise an error instead of silently changing the evaluated sample.

The supplied data folders all define the same default label table: background 0 and foreground labels 1–35. For another label scheme, pass a JSON list with `--label-ids-json` during training or conventional registration. Learned inference restores the label table from its checkpoint. Use the same label table as VoteMorph for comparison. Training/validation currently require labels even when `--dice-weight 0`; testing supports `--no-labels`.

## Run the full baseline campaign

From the combined archive root:

```bash
bash run_baselines.sh \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --test-pairs-json /path/to/registration_test.json \
    --device cuda \
    --prealign none \
    --epochs 200 \
    --patience 10 \
    --output-root experiments/baselines
```

The default phase is `all`: each learned model trains/resumes and then tests `best.pt` (highest validation score) into `testing/`; conventional methods perform registration/evaluation only into `testing/`. Execution is serial. Architecture sweeps are explicit: select names with --models or use --all-variants. Default execution preserves the original campaign selection.

Useful selections:

```bash
bash run_baselines.sh --models VoxelMorph MIDIR TransMorph --phase train --root-dir /path/to/dataset
bash run_baselines.sh --models VoxelMorph MIDIR TransMorph --phase test --root-dir /path/to/dataset
bash run_baselines.sh --models NiftyReg SyN LDDMM deedsBCV --phase test --root-dir /path/to/dataset
bash run_baselines.sh --models VoxelMorph TransMorph --phase train --sim-loss mind --root-dir /path/to/dataset
bash run_baselines.sh --models UTSRMorph OTMorph GroupMorph ModeTv2 TransMatch GMF --root-dir /path/to/dataset
bash run_baselines.sh --models UTSRMorph OTMorph --model-lr UTSRMorph=0.0002 --model-smooth-weight OTMorph=2 --root-dir /path/to/dataset
bash run_baselines.sh --dry-run --root-dir /path/to/dataset
```

`--sim-loss`, `--sim-weight`, `--sim-alpha` and `--lncc-window` are forwarded to every learned training command. Conventional methods ignore them. `--model-lr MODEL=LR` and `--model-smooth-weight MODEL=W` (repeatable) set a value for one model only, e.g. a published per-model setting; they override the shared `--smooth-weight`. See [Image similarity options](#image-similarity-options).

Pass your explicit pair JSON arguments in these examples as needed. `--dry-run` prints the actual commands and does not import PyTorch or launch work. When rerun, completed training is reused, but testing creates a new result directory rather than overwriting earlier results. To avoid redoing completed tests, select only the remaining models or use `--phase train`.

Campaign output layout:

```text
experiments/baselines/<model>/training/best.pt
experiments/baselines/<model>/training/last.pt
experiments/baselines/<model>/training/history.csv
experiments/baselines/<model>/training/training_result.json
experiments/baselines/<model>/testing/run_XXXXXXXX/
experiments/baselines/<conventional method>/testing/run_XXXXXXXX/
```

## Individual training and testing commands

These commands are run from the combined archive root. They use the same output layout as the campaign launcher. Replace the dataset and JSON paths. Individual project archives work equally well: run from their parent directory, or remove the project-folder prefix when inside that project.

### B01: VoxelMorph

```bash
python VoxelMorph/train_vxm.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/VoxelMorph/training
```

```bash
python VoxelMorph/infer.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/VoxelMorph/training/best.pt \
    --output-dir experiments/baselines/VoxelMorph/testing
```

Shell entry points in `VoxelMorph/`: `run_train_VoxelMorph.sh` and `run_test_VoxelMorph.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B02: VxmDense_1

```bash
python VoxelMorph/train_VxmDense_1.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/VxmDense_1/training
```

```bash
python VoxelMorph/infer_VxmDense_1.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/VxmDense_1/training/best.pt \
    --output-dir experiments/baselines/VxmDense_1/testing
```

Shell entry points in `VoxelMorph/`: `run_train_VxmDense_1.sh` and `run_test_VxmDense_1.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B03: VxmDense_2

```bash
python VoxelMorph/train_VxmDense_2.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/VxmDense_2/training
```

```bash
python VoxelMorph/infer_VxmDense_2.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/VxmDense_2/training/best.pt \
    --output-dir experiments/baselines/VxmDense_2/testing
```

Shell entry points in `VoxelMorph/`: `run_train_VxmDense_2.sh` and `run_test_VxmDense_2.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B04: VxmDensex2

```bash
python VoxelMorph/train_VxmDensex2.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/VxmDensex2/training
```

```bash
python VoxelMorph/infer_VxmDensex2.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/VxmDensex2/training/best.pt \
    --output-dir experiments/baselines/VxmDensex2/testing
```

Shell entry points in `VoxelMorph/`: `run_train_VxmDensex2.sh` and `run_test_VxmDensex2.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B05: VxmDense_huge

```bash
python VoxelMorph/train_VxmDense_huge.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/VxmDense_huge/training
```

```bash
python VoxelMorph/infer_VxmDense_huge.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/VxmDense_huge/training/best.pt \
    --output-dir experiments/baselines/VxmDense_huge/testing
```

Shell entry points in `VoxelMorph/`: `run_train_VxmDense_huge.sh` and `run_test_VxmDense_huge.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B06: VoxelMorph-diff

```bash
python VoxelMorph-diff/train_vxm_diff.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/VoxelMorph-diff/training
```

```bash
python VoxelMorph-diff/infer.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/VoxelMorph-diff/training/best.pt \
    --output-dir experiments/baselines/VoxelMorph-diff/testing
```

Shell entry points in `VoxelMorph-diff/`: `run_train_VoxelMorph-diff.sh` and `run_test_VoxelMorph-diff.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B07: CycleMorph

```bash
python CycleMorph/train_CycleMorph.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/CycleMorph/training
```

```bash
python CycleMorph/infer.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/CycleMorph/training/best.pt \
    --output-dir experiments/baselines/CycleMorph/testing
```

Shell entry points in `CycleMorph/`: `run_train_CycleMorph.sh` and `run_test_CycleMorph.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B08: MIDIR

```bash
python MIDIR/train_MIDIR.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/MIDIR/training
```

```bash
python MIDIR/infer.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/MIDIR/training/best.pt \
    --output-dir experiments/baselines/MIDIR/testing
```

Shell entry points in `MIDIR/`: `run_train_MIDIR.sh` and `run_test_MIDIR.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B10: PVT

```bash
python Baseline_Transformers/train_PVT.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/PVT/training
```

```bash
python Baseline_Transformers/infer_PVT.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/PVT/training/best.pt \
    --output-dir experiments/baselines/PVT/testing
```

Shell entry points in `Baseline_Transformers/`: `run_train_PVT.sh` and `run_test_PVT.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B11: ViTVNet

```bash
python Baseline_Transformers/train_ViTVNet.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/ViTVNet/training
```

```bash
python Baseline_Transformers/infer_ViTVNet.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/ViTVNet/training/best.pt \
    --output-dir experiments/baselines/ViTVNet/testing
```

Shell entry points in `Baseline_Transformers/`: `run_train_ViTVNet.sh` and `run_test_ViTVNet.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B12: nnFormer

```bash
python Baseline_Transformers/train_nnFormer.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/nnFormer/training
```

```bash
python Baseline_Transformers/infer_nnFormer.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/nnFormer/training/best.pt \
    --output-dir experiments/baselines/nnFormer/testing
```

Shell entry points in `Baseline_Transformers/`: `run_train_nnFormer.sh` and `run_test_nnFormer.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B13: TransMorph

```bash
python TransMorph/train_TransMorph.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/TransMorph/training
```

```bash
python TransMorph/infer_TransMorph.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/TransMorph/training/best.pt \
    --output-dir experiments/baselines/TransMorph/testing
```

Shell entry points in `TransMorph/`: `run_train_TransMorph.sh` and `run_test_TransMorph.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B14: TransMorph-No-Conv-Skip

```bash
python TransMorph/train_TransMorph-No-Conv-Skip.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/TransMorph-No-Conv-Skip/training
```

```bash
python TransMorph/infer_TransMorph-No-Conv-Skip.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/TransMorph-No-Conv-Skip/training/best.pt \
    --output-dir experiments/baselines/TransMorph-No-Conv-Skip/testing
```

Shell entry points in `TransMorph/`: `run_train_TransMorph-No-Conv-Skip.sh` and `run_test_TransMorph-No-Conv-Skip.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B15: TransMorph-No-Trans-Skip

```bash
python TransMorph/train_TransMorph-No-Trans-Skip.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/TransMorph-No-Trans-Skip/training
```

```bash
python TransMorph/infer_TransMorph-No-Trans-Skip.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/TransMorph-No-Trans-Skip/training/best.pt \
    --output-dir experiments/baselines/TransMorph-No-Trans-Skip/testing
```

Shell entry points in `TransMorph/`: `run_train_TransMorph-No-Trans-Skip.sh` and `run_test_TransMorph-No-Trans-Skip.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B16: TransMorph-No-Skip

```bash
python TransMorph/train_TransMorph-No-Skip.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/TransMorph-No-Skip/training
```

```bash
python TransMorph/infer_TransMorph-No-Skip.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/TransMorph-No-Skip/training/best.pt \
    --output-dir experiments/baselines/TransMorph-No-Skip/testing
```

Shell entry points in `TransMorph/`: `run_train_TransMorph-No-Skip.sh` and `run_test_TransMorph-No-Skip.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B17: TransMorph-Lrn

```bash
python TransMorph/train_TransMorph-Lrn.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/TransMorph-Lrn/training
```

```bash
python TransMorph/infer_TransMorph-Lrn.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/TransMorph-Lrn/training/best.pt \
    --output-dir experiments/baselines/TransMorph-Lrn/testing
```

Shell entry points in `TransMorph/`: `run_train_TransMorph-Lrn.sh` and `run_test_TransMorph-Lrn.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B18: TransMorph-Sin

```bash
python TransMorph/train_TransMorph-Sin.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/TransMorph-Sin/training
```

```bash
python TransMorph/infer_TransMorph-Sin.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/TransMorph-Sin/training/best.pt \
    --output-dir experiments/baselines/TransMorph-Sin/testing
```

Shell entry points in `TransMorph/`: `run_train_TransMorph-Sin.sh` and `run_test_TransMorph-Sin.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B19: TransMorph-No-RelPosEmbed

```bash
python TransMorph/train_TransMorph-No-RelPosEmbed.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/TransMorph-No-RelPosEmbed/training
```

```bash
python TransMorph/infer_TransMorph-No-RelPosEmbed.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/TransMorph-No-RelPosEmbed/training/best.pt \
    --output-dir experiments/baselines/TransMorph-No-RelPosEmbed/testing
```

Shell entry points in `TransMorph/`: `run_train_TransMorph-No-RelPosEmbed.sh` and `run_test_TransMorph-No-RelPosEmbed.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B20: TransMorph-Large

```bash
python TransMorph/train_TransMorph-Large.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/TransMorph-Large/training
```

```bash
python TransMorph/infer_TransMorph-Large.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/TransMorph-Large/training/best.pt \
    --output-dir experiments/baselines/TransMorph-Large/testing
```

Shell entry points in `TransMorph/`: `run_train_TransMorph-Large.sh` and `run_test_TransMorph-Large.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B21: TransMorph-Small

```bash
python TransMorph/train_TransMorph-Small.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/TransMorph-Small/training
```

```bash
python TransMorph/infer_TransMorph-Small.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/TransMorph-Small/training/best.pt \
    --output-dir experiments/baselines/TransMorph-Small/testing
```

Shell entry points in `TransMorph/`: `run_train_TransMorph-Small.sh` and `run_test_TransMorph-Small.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B22: TransMorph-Tiny

```bash
python TransMorph/train_TransMorph-Tiny.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/TransMorph-Tiny/training
```

```bash
python TransMorph/infer_TransMorph-Tiny.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/TransMorph-Tiny/training/best.pt \
    --output-dir experiments/baselines/TransMorph-Tiny/testing
```

Shell entry points in `TransMorph/`: `run_train_TransMorph-Tiny.sh` and `run_test_TransMorph-Tiny.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B23: TransMorph_diff

```bash
python TransMorph/train_TransMorph_diff.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/TransMorph_diff/training
```

```bash
python TransMorph/infer_TransMorph_diff.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/TransMorph_diff/training/best.pt \
    --output-dir experiments/baselines/TransMorph_diff/testing
```

Shell entry points in `TransMorph/`: `run_train_TransMorph_diff.sh` and `run_test_TransMorph_diff.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B24: TransMorph_bspl

```bash
python TransMorph/train_TransMorph_bspl.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/TransMorph_bspl/training
```

```bash
python TransMorph/infer_TransMorph_bspl.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/TransMorph_bspl/training/best.pt \
    --output-dir experiments/baselines/TransMorph_bspl/testing
```

Shell entry points in `TransMorph/`: `run_train_TransMorph_bspl.sh` and `run_test_TransMorph_bspl.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B25: TransMorph_Bayes

```bash
python TransMorph/train_TransMorph_Bayes.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/TransMorph_Bayes/training
```

```bash
python TransMorph/infer_TransMorph_Bayes.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/TransMorph_Bayes/training/best.pt \
    --output-dir experiments/baselines/TransMorph_Bayes/testing
```

Shell entry points in `TransMorph/`: `run_train_TransMorph_Bayes.sh` and `run_test_TransMorph_Bayes.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B26: NiftyReg

```bash
python NiftyReg/infer_NiftyReg.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --prealign none \
    --output-dir experiments/baselines/NiftyReg/testing
```

Shell entry points in `NiftyReg/`: `run_test_NiftyReg.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B27: SyN

```bash
python SyN/infer_SyN.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --prealign none \
    --output-dir experiments/baselines/SyN/testing
```

Shell entry points in `SyN/`: `run_test_SyN.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B28: LDDMM

```bash
python LDDMM/infer_LDDMM.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --prealign none \
    --output-dir experiments/baselines/LDDMM/testing
```

Shell entry points in `LDDMM/`: `run_test_LDDMM.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B29: deedsBCV

```bash
python deedsBCV/infer_deedsBCV.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --prealign none \
    --output-dir experiments/baselines/deedsBCV/testing
```

Shell entry points in `deedsBCV/`: `run_test_deedsBCV.sh`. Pass the same CLI arguments. The shell scripts default to project-local `experiments/<model>/training` and `testing`; use `--output-dir`/`--checkpoint` explicitly to match a campaign location.

### B30: UTSRMorph

```bash
python UTSRMorph/train_UTSRMorph.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/UTSRMorph/training
```

```bash
python UTSRMorph/infer_UTSRMorph.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/UTSRMorph/training/best.pt \
    --output-dir experiments/baselines/UTSRMorph/testing
```

Official configuration `UTSRMorph` (embed 96, depths 2-2-4-2). Window size = padded grid/32. The abdomen recipe passes `--model-lr UTSRMorph=0.0002` (paper value). Shell entry points in `UTSRMorph/`: `run_train_UTSRMorph.sh` and `run_test_UTSRMorph.sh`. Source, patches and settings: `UTSRMorph/README_UTSRMORPH.md`.

### B31: UTSRMorph-Small

```bash
python UTSRMorph/train_UTSRMorph-Small.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/UTSRMorph-Small/training
```

```bash
python UTSRMorph/infer_UTSRMorph-Small.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/UTSRMorph-Small/training/best.pt \
    --output-dir experiments/baselines/UTSRMorph-Small/testing
```

Embed 48, depths 2-2-2-2 (used by the official OASIS script). Shell entry points in `UTSRMorph/`: `run_train_UTSRMorph-Small.sh` and `run_test_UTSRMorph-Small.sh`. Source, patches and settings: `UTSRMorph/README_UTSRMORPH.md`.

### B32: UTSRMorph-Large

```bash
python UTSRMorph/train_UTSRMorph-Large.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/UTSRMorph-Large/training
```

```bash
python UTSRMorph/infer_UTSRMorph-Large.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/UTSRMorph-Large/training/best.pt \
    --output-dir experiments/baselines/UTSRMorph-Large/testing
```

Embed 128, depths 2-2-18-2 (paper Table I); about 14 GiB at the OASIS grid. Shell entry points in `UTSRMorph/`: `run_train_UTSRMorph-Large.sh` and `run_test_UTSRMorph-Large.sh`. Source, patches and settings: `UTSRMorph/README_UTSRMORPH.md`.

### B33: OTMorph

```bash
python OTMorph/train_OTMorph.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/OTMorph/training
```

```bash
python OTMorph/infer_OTMorph.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/OTMorph/training/best.pt \
    --output-dir experiments/baselines/OTMorph/testing
```

Transport UNet, diffeomorphic registration U-Net and transport critic trained together; `--ot-alpha 10`, `--ot-steps 100`, lr 2e-4. About 36 GiB at the OASIS grid. The recipes pass `--model-smooth-weight OTMorph=2` (official value). Shell entry points in `OTMorph/`: `run_train_OTMorph.sh` and `run_test_OTMorph.sh`. Source, patches and settings: `OTMorph/README_OTMORPH.md`.

### B34: GroupMorph

```bash
python GroupMorph/train_GroupMorph.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/GroupMorph/training
```

```bash
python GroupMorph/infer_GroupMorph.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/GroupMorph/training/best.pt \
    --output-dir experiments/baselines/GroupMorph/testing
```

Groups (4, 2, 2), 8 basic channels (official train.py). Regularizer: the network's own per-level smoothness, weighted by `--smooth-weight`. Shell entry points in `GroupMorph/`: `run_train_GroupMorph.sh` and `run_test_GroupMorph.sh`. Source, patches and settings: `GroupMorph/README_GROUPMORPH.md`.

### B35: ModeTv2

```bash
python ModeTv2/train_ModeTv2.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/ModeTv2/training
```

```bash
python ModeTv2/infer_ModeTv2.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/ModeTv2/training/best.pt \
    --output-dir experiments/baselines/ModeTv2/testing
```

Small model (8 first-layer channels, heads 8-4-2-1-1). Uses the compiled `modet` CUDA extension when installed (`cd ModeTv2/modet && pip install .`), otherwise an equivalent PyTorch operator. Shell entry points in `ModeTv2/`: `run_train_ModeTv2.sh` and `run_test_ModeTv2.sh`. Source, patches and settings: `ModeTv2/README_MODETV2.md`.

### B36: ModeTv2-Large

```bash
python ModeTv2/train_ModeTv2-Large.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/ModeTv2-Large/training
```

```bash
python ModeTv2/infer_ModeTv2-Large.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/ModeTv2-Large/training/best.pt \
    --output-dir experiments/baselines/ModeTv2-Large/testing
```

32 first-layer channels, head dimension 12, heads 32-16-8-4-1 (paper); about 21 GiB at the OASIS grid. Shell entry points in `ModeTv2/`: `run_train_ModeTv2-Large.sh` and `run_test_ModeTv2-Large.sh`. Source, patches and settings: `ModeTv2/README_MODETV2.md`.

### B37: ModeTv2-diff

```bash
python ModeTv2/train_ModeTv2-diff.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/ModeTv2-diff/training
```

```bash
python ModeTv2/infer_ModeTv2-diff.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/ModeTv2-diff/training/best.pt \
    --output-dir experiments/baselines/ModeTv2-diff/testing
```

Small model with scaling-and-squaring integration at each level (official models_cuda_diff.py). Shell entry points in `ModeTv2/`: `run_train_ModeTv2-diff.sh` and `run_test_ModeTv2-diff.sh`. Source, patches and settings: `ModeTv2/README_MODETV2.md`.

### B38: ModeTv2-diff-Large

```bash
python ModeTv2/train_ModeTv2-diff-Large.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/ModeTv2-diff-Large/training
```

```bash
python ModeTv2/infer_ModeTv2-diff-Large.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/ModeTv2-diff-Large/training/best.pt \
    --output-dir experiments/baselines/ModeTv2-diff-Large/testing
```

Large diffeomorphic model; about 22 GiB at the OASIS grid. Shell entry points in `ModeTv2/`: `run_train_ModeTv2-diff-Large.sh` and `run_test_ModeTv2-diff-Large.sh`. Source, patches and settings: `ModeTv2/README_MODETV2.md`.

### B39: TransMatch

```bash
python TransMatch/train_TransMatch.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --sim-loss lncc --smooth-weight 4 \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/TransMatch/training
```

```bash
python TransMatch/infer_TransMatch.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/TransMatch/training/best.pt \
    --output-dir experiments/baselines/TransMatch/testing
```

Official network (dual-stream Swin encoder, embed 96, depths 2-2-4-2, cross-attention at four levels); window = padded grid/32. Paper settings: LNCC with λ = 4, lr 4e-4 (the parser default); `brain_inter.sh` passes `--model-smooth-weight TransMatch=4`. About 17 GiB at the OASIS grid; 70.8 M parameters used of 112.4 M built (the released forward pass never calls `fixed_lwsa`). Shell entry points in `TransMatch/`: `run_train_TransMatch.sh` and `run_test_TransMatch.sh`. Source, patches and settings: `TransMatch/README_TRANSMATCH.md`.

### B40: GMF

```bash
python GMF/train_GMF.py \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda \
    --sim-loss lncc --smooth-weight 1 \
    --epochs 200 --patience 10 --val-every 1 --resume auto \
    --output-dir experiments/baselines/GMF/training
```

```bash
python GMF/infer_GMF.py \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --split test --device cuda \
    --checkpoint experiments/baselines/GMF/training/best.pt \
    --output-dir experiments/baselines/GMF/testing
```

Implemented from the paper (Optics and Laser Technology 2026); no official code is released. It has a five-level shared encoder with TMAF (multi-scale convolutions, channel and spatial attention) and a coarse-to-fine decoder with GDLAM (channel attention, channel shuffle, spatial attention). Fields are fused as ϕ_s = ϕ_{s−1}∘φ_s + φ_s. Paper settings are λ = 1 and lr 1e-4, the shared defaults. It has 28.05 M parameters and needs about 14 GiB at the OASIS grid. Shell entry points in `GMF/`: `run_train_GMF.sh` and `run_test_GMF.sh`. Implementation choices: `GMF/README_GMF.md`.

## Resume and early stopping

`--resume auto` is the default. A fresh output directory starts a run; an existing `last.pt` resumes the saved model, optimizer, completed epoch, data-loader generator, random states and early-stopping counter. No checkpoint is deleted. A nonempty run without a usable selected checkpoint is rejected.

Patience counts consecutive **validation checks** without a Dice improvement larger than `--min-delta`. With defaults `--val-every 1 --patience 10 --min-delta 0`, the run stops after five consecutive non-improving validation epochs. The counter resets on improvement. Tied Dice counts as no improvement. `--patience 0` disables early stopping.

`--epochs` is a total budget, not additional epochs on resume. Architecture, loss weights, normalization, rigid setting, optimizer learning rate and selected pair lists are restored from the checkpoint. Runtime settings such as device, workers, patience and validation frequency can be changed. To change a scientific configuration or loss, start a new output folder. The similarity settings (`--sim-loss`, `--sim-weight`, `--sim-alpha`, `--lncc-window`) are saved in the checkpoint and restored on resume. Explicitly passing a different value is rejected. Checkpoints written before these options existed restore as `mse` with weight 1, their original objective.

Explicit resume example:

```bash
python VoxelMorph/train_vxm.py \
    --root-dir /path/to/dataset \
    --resume experiments/baselines/VoxelMorph/training/last.pt \
    --output-dir experiments/baselines/VoxelMorph/training \
    --epochs 200 --patience 10
```

Use the same output folder when continuing a run so its best checkpoint and history remain together. Updated checkpoints use format version 3. Metadata-bearing checkpoints from the supplied older routines (versions 1/2) can be read; missing Dice supervision settings restore as weight 0 to preserve their original objective. For older checkpoints, the stopped counter is recovered from the existing history when available. Raw legacy state dictionaries without preprocessing metadata are rejected.

Training uses a per-output file lock to prevent two processes from writing to the same run. Stop a process with Ctrl+C when needed; restarting continues from the last fully saved epoch. An interrupted partial epoch is repeated. Checkpoints are written atomically.

## Smoke tests

Each model has a `run_smoke_test_<model>.sh` script. Learned smoke tests use the first 3 training pairs, first 2 validation pairs, 1 epoch, a saved/reloaded best checkpoint and inference on the same 2 validation pairs. This avoids depending on test labels for pipeline checks.

```bash
bash VoxelMorph/run_smoke_test_VoxelMorph.sh \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --prealign none --device cuda
```

Run all smoke tests from the combined package:

```bash
bash run_baselines.sh --phase smoke \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --device cuda
```

Learned smoke tests accept `--sim-loss` (default `mse`); `run_baselines.sh --phase smoke --sim-loss <name>` forwards it. Conventional smoke tests register 2 validation pairs, with no training stage. They shorten SyN iterations to `5 2 0`, LDDMM iterations to `2`, and NiftyReg iterations to `5`; deeds uses its normal grid settings. These are pipeline checks, not reported accuracy experiments. A passed check creates `smoke_result.json`.

Learned projects also include a data-free PyTorch check for forward/backward execution, Dice gradients, displacement direction and checkpoint replay:

```bash
python MIDIR/verify_baseline.py --model MIDIR --device cuda
python TransMorph/verify_baseline.py --model TransMorph_Bayes --device cuda
```

Default synthetic volume size is `32 32 32`, adjustable with `--shape`; each dimension must be a multiple of 32. Individual `--help` outputs and `DEFAULT_PARAMETERS.json` list the routine parameters. The learned smoke test uses actual full dataset volumes and the full supplied architecture.

## Losses, preprocessing and model geometry

The supplied model adapters keep their native losses by default (`--sim-loss mse`). The image-similarity term can be replaced; see [Image similarity options](#image-similarity-options). The new training routine adds `dice_weight × soft_Dice_loss` to their returned total loss. The default Dice weight is 2.0, matching the requested VoteMorph experiment setting. `--dice-weight 0` runs the native baseline loss. The differentiable foreground-label Dice uses linear label-probability warping; evaluation uses nearest-neighbor integer labels. Dice is computed in chunks with recomputation to reduce retained one-hot tensors.

| Models | Native loss | Default LR |
| --- | --- | --- |
| VoxelMorph, PVT, ViTVNet, nnFormer, TransMorph, TransMorph-Bayes | MSE + 0.02 × displacement-gradient regularization | 0.0001 |
| MIDIR, TransMorph_bspl | MSE + 0.02 × velocity-gradient regularization | 0.0001 |
| VoxelMorph-diff, TransMorph_diff | MSE / image_sigma² + supplied probabilistic regularizer | 0.0001 |
| CycleMorph | Bidirectional MSE and smoothness + 0.1 × cycle reconstruction + 0.5 × identity reconstruction | 0.0002 |

CycleMorph retains both networks during training; reported test registration is one moving-to-fixed direction. The added Dice term supervises this forward direction. Probabilistic variants retain their native stochastic training behavior and deterministic mean prediction at evaluation. Bayes retains dropout at inference: by default it averages 8 displacement samples and then warps with that mean displacement. It does not select the best sample using test labels or test error.

### Image similarity options

`--sim-loss` replaces the image-similarity term inside each learned model's native loss. Regularizers, CycleMorph cycle/identity terms and the added Dice term are unchanged. The default `mse` is the original objective: it reproduces the original training loss exactly and stays unmasked. All other options are weighted by the target image's brain mask. Every option is minimized. The losses are defined in `similarity_losses.py`, one copy in each learned project folder, with the same definitions as VoteMorph `model/losses.py`.

| `--sim-loss` | Loss | Notes |
| --- | --- | --- |
| `mse` | Mean squared intensity difference | Default; original baseline objective. Mono-modal. |
| `lncc` | -(local squared correlation) | Mono-modal. Window from `--lncc-window` (default 9). |
| `hybrid` | alpha·LNCC + (1-alpha)·MSE | `--sim-alpha` sets alpha (default 0.5). |
| `mi` | -Mutual information | Multimodal. 32-bin Gaussian Parzen joint histogram. |
| `nmi` | -(H(A)+H(B))/H(A,B) | Multimodal normalized MI (Studholme); range about [-2,-1]. |
| `ccre` | -Cross-cumulative residual entropy | Multimodal (Wang et al., 2005), from the same 32-bin histogram. Not symmetric in the two images. |
| `ngf` | mean(1 - cos²θ) between image gradients | Gradient orientation / normalized gradient fields. Multimodal; ε = 0.01 on the [0,1] scale. Range [0,1]. |
| `mind` | Mean squared MIND-SSC descriptor difference | Multimodal (Heinrich et al., 2013). 12 channels, dilation 2, patch radius 1. |

Before computing the five multimodal losses, each image is rescaled to [0,1] using its own minimum and maximum inside the mask. The range is detached. The MI, NMI and CCRE histograms are accumulated in voxel chunks with gradient checkpointing, which keeps full-volume memory bounded. The bin count, NGF ε and MIND radius/dilation are constructor defaults in `similarity_losses.py`, not command-line flags.

The trained objective is `sim_weight × similarity + native regularization (+ dice_weight × Dice)`. For CycleMorph, the similarity is applied in both directions: forward against the fixed mask and backward against the moving mask.

| Models | `mse` (default) | Other `--sim-loss` values |
| --- | --- | --- |
| Deterministic models | `sim_weight` × MSE | `sim_weight` × selected loss |
| VoxelMorph-diff, TransMorph_diff | `sim_weight` × MSE / image_sigma² (original likelihood) | `sim_weight` × selected loss; no image_sigma scaling |

Weight guidance:

- The default weights were tuned for MSE. Retune `--smooth-weight` or `--sim-weight` for each loss, because the scales differ: MSE on robust-normalized images is about 1e-3–1e-2, MI about 0.1–1, NMI about 1–2, and NGF/MIND about 0.1–1.
- With the default image_sigma 0.01, the probabilistic MSE term is multiplied by 10,000. A non-MSE loss with `--sim-weight 1` is therefore dominated by the KL prior, and the network barely deforms. Increase `--sim-weight` by several orders of magnitude for VoxelMorph-diff and TransMorph_diff.

With `--monitor loss`, the validation loss is the selected unweighted similarity rather than MSE, computed with the fixed mask. With `--monitor dice`, selection is unaffected. Inference never uses the similarity loss.

The conventional methods run external optimizers and do not use these losses. Their own metric options cover the same ideas: SyN `--syn-metric mattes` (MI) or `CC`, NiftyReg reg_f3d (NMI by default) and deedsBCV (MIND-SSC by construction).

Normalization defaults to masked robust 1st–99th percentile scaling, clipped to [0,1]. It is fit separately to each input image using its brain mask. `minmax`, `zscore` and `none` are also available. Conventional non-rigid optimization receives the same selected normalized inputs. Final metric images remain in their saved native intensity units.

Volume size comes from the first fixed training image and is saved in the checkpoint. No image is resized to a hard-coded shape. Learned inputs are padded at the high end to multiples of 16 for VoxelMorph, VoxelMorph-diff, CycleMorph and MIDIR, or multiples of 32 for transformer models. Predictions are cropped back to the native grid. Every fixed image must match that shape and voxel basis.

With `--prealign none`, moving and fixed images must already share the same voxel grid. With `--prealign rigid`, the common ANTs rigid stage supplies cached prealigned inputs. The final original-image resampling composes rigid and non-rigid transforms and is evaluated on the fixed grid. Brain masks always remain distinct from segmentation labels.

The conventional implementations keep their core algorithms: SyNOnly from ANTsPy, the supplied torch_lddmm optimizer, reg_f3d from NiftyReg, and the compiled deedsBCV optimizer. Rigid handling and evaluation are standardized in the surrounding routine. In particular, the optional rigid stage now uses ANTs consistently across methods; NiftyReg no longer independently adds a second reg_aladin stage.

ANTs forward transforms and SyNOnly initialization follow the [ANTsPy registration interface](https://antspy.readthedocs.io/en/latest/api/ants.registration.html). NiftyReg dense displacement export uses the documented [`reg_transform -disp` conversion](https://github.com/KCL-BMEIS/niftyreg/blob/master/reg-apps/reg_transform.cpp).

## Evaluation metrics and saved results

The exact updated VoteMorph `evaluation_metrics.py`, `evaluation.py`, `evaluate_votemorph.py` and `cell_geometry.py` are reused byte-for-byte in every project. This standardizes image resampling for scoring, foreground label aggregation and deformation metrics.

| Metric | Better | Region/convention |
| --- | --- | --- |
| Dice | Higher | Foreground macro mean on the full fixed label grid |
| HD95 / HDDist95 | Lower | Pooled bidirectional 95th-percentile boundary distance per label, then label macro mean |
| ASSD | Lower | Pooled bidirectional mean boundary distance per label, then label macro mean |
| SSIM | Higher | 3D Gaussian-window SSIM averaged in the fixed brain mask |
| PSNR | Higher | dB in fixed brain mask with the observed fixed intensity range |
| MAE / RMSE | Lower | Saved native image intensity errors in fixed brain mask |
| NCC / MSE | Higher / lower | Original normalized-input image convention |
| Nonpositive/negative Jacobian | Lower | Composite deformation, full grid and brain ROI |
| Optional cell folding | Lower | Six oriented tetrahedra per voxel cell; enable `--cell-metrics` |

Final and `prealigned_` Dice, HD95, ASSD, SSIM, PSNR, MAE and RMSE are reported. Prealigned scores measure the input alignment after optional rigid preprocessing and before the learned/optimized non-rigid deformation.

Surface distances account for the fixed affine and convert declared meter/mm/micron units to mm. Check `surface_distance_units`; unknown header units remain explicitly unknown. Background and labels absent in both arrays are excluded. If a foreground structure is absent on only one side, its distance is infinite and is included; explicit per-label presence counters are saved.

HD95 and ASSD use 6-connected boundary voxel centers, with no surfel-area weighting. SSIM uses sigma 1.5 voxels, an 11-voxel Gaussian window, population covariance, K1=0.01, K2=0.03 and reflect padding. Its mean is over fixed brain-mask centers; windows may include adjacent background.

New image metrics use saved native-intensity images. Their shared final/prealigned data range is `max(fixed[mask]) - min(fixed[mask])`. Constant-range images produce null SSIM/PSNR. A perfect positive-range image match produces infinite PSNR. Infinity is encoded as `"+inf"` in strict JSON and CSV; missing values are JSON null / empty CSV cells. Aggregate summaries preserve infinity and report finite/infinite/missing counts.

Without labels, use `--no-labels` during testing. Image and deformation metrics remain available; Dice and surface metrics are null. Training still requires labeled validation. To test on validation pairs, use `--split val --test-pairs-json /path/to/registration_val.json`; filenames are then resolved in the validation folders.

Each test call creates a new `run_*` directory containing the model CSV, `summary.json`, `additional_metrics.txt`, `metric_definitions.json`, `run_config.json`, `pairs.json` and per-pair images, labels, transforms, dense fields and metrics. Learned inference times network forward computation only. Conventional timing covers non-rigid optimization and conversion to a dense field. Neither includes cached rigid preparation or metric calculation, so these timing columns describe different computational scopes.

To recompute metrics without rerunning registration:

```bash
python VoxelMorph/evaluate_votemorph.py \
    --inference-dir /path/to/completed/testing/run_XXXXXXXX
```

The evaluator operates on saved outputs on CPU and creates a new `reevaluation/run_*` directory. It can be called from any updated project. Earlier baseline outputs may lack the fixed mask/prealigned images or run manifest; those runs need one new inference pass with these routines before offline reevaluation is possible.

## All parameter defaults

The tables below are generated directly from the finished command-line parsers. Environment-dependent paths are written symbolically: $SCRIPT_DIR is the launcher directory, and $HOME is your home directory. `DEFAULT_PARAMETERS.json` contains a complete per-model, per-command copy including choices, argument counts and required flags. Parameters not exposed on the CLI remain in the supplied model/configuration source; they are not changed by the campaign.

### Shared data and execution parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `--root-dir` | `.` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `dataset.json` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `imagesTr` | training-images folder |
| `--masks-dir` | `masksTr` | training-masks folder |
| `--labels-dir` | `labelsTr` | training-labels folder |
| `--val-images-dir` | `imagesVal` | val-images folder |
| `--val-masks-dir` | `masksVal` | val-masks folder |
| `--val-labels-dir` | `labelsVal` | val-labels folder |
| `--test-images-dir` | `imagesTs` | test-images folder |
| `--test-masks-dir` | `masksTs` | test-masks folder |
| `--test-labels-dir` | `labelsTs` | test-labels folder |
| `--cache-dir` | `rigid_cache` | Reusable ANTs rigid cache |
| `--device` | `cuda` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress` / `--no-progress` | `Enabled` | Show progress bars |
| `--variant` | `Not supplied` | Exact supplied architecture; training uses entry default, testing restores checkpoint Choices: VxmDense_1, VxmDense_2, VxmDensex2, VxmDense_huge. |
| `--output-root` | `experiments` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs` / `--no-profile-macs` | `Enabled` | Count supported-operation GMACs on the first step; no extra model forward |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

### Shared learned training parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `--prealign` | `none` | Optional ANTs rigid prealignment Choices: none, rigid. |
| `--normalization` | `robust` | Masked network/optimizer input normalization Choices: robust, minmax, zscore, none. |
| `--label-ids-json` | `Not supplied` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `Not supplied` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `Not supplied` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `Not supplied` | Use the first N training pairs |
| `--val-limit` | `Not supplied` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `mse` | Image similarity Choices: mse, lncc, hybrid, mi, nmi, ccre, ngf, mind. mse is the original objective. |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `5` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--min-delta` | `0.0` | Minimum validation Dice improvement |
| `--resume` | `auto` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `Not set; automatic resume enabled` | Require a fresh output directory |
| `--output-dir` | `Not supplied` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |

The automatic output uses --output-root/selected-variant/training; inference uses the saved run name. Explicit --output-dir overrides it. CycleMorph uses LR 0.0002; all other learned models use 0.0001. `--smooth-weight` is accepted for a uniform interface but is unused by the two probabilistic variants, which use their supplied prior regularizers.

### Shared learned testing parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `--split` | `test` | Select manifest key and image folders Choices: train, val, test. |
| `--test-pairs-json` / `--pairs-json` | `Not supplied` | Explicit pairs JSON for the selected split |
| `--limit` | `Not supplied` | Evaluate the first N pairs |
| `--labels` / `--no-labels` | `Enabled` | Read segmentation labels and compute label metrics |
| `--cell-metrics` / `--no-cell-metrics` | `Disabled` | Compute the optional six-tetrahedron cell folding metric |
| `--output-dir` | `Not supplied` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--checkpoint` | `Required` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `Disabled` | Allow diagnostic evaluation on training subjects |

Learned testing restores prealignment, normalization, label table, architecture and Bayes sample count from the checkpoint; these are not inference CLI overrides.

### Model-specific training parameters

#### VoxelMorph-diff

| Parameter | Default | Description |
| --- | --- | --- |
| `--image-sigma` | `0.01` | Probabilistic image likelihood scale |
| `--prior-lambda` | `10.0` | Probabilistic variance prior weight |
| `--prior-lambda-mean` | `10.0` | Probabilistic mean prior weight |
| `--integration-steps` | `7` | Scaling and squaring steps |

#### CycleMorph

| Parameter | Default | Description |
| --- | --- | --- |
| `--cycle-weight` | `0.1` | Cycle reconstruction loss weight |
| `--identity-weight` | `0.5` | Identity reconstruction loss weight |

#### MIDIR

| Parameter | Default | Description |
| --- | --- | --- |
| `--control-spacing` | `3 3 3` | B-spline control point spacing in voxels |
| `--integration-steps` | `7` | Scaling and squaring steps |

#### TransMorph_diff

| Parameter | Default | Description |
| --- | --- | --- |
| `--image-sigma` | `0.01` | Probabilistic image likelihood scale |
| `--prior-lambda` | `10.0` | Probabilistic variance prior weight |
| `--prior-lambda-mean` | `10.0` | Probabilistic mean prior weight |
| `--integration-steps` | `7` | Scaling and squaring steps |

#### TransMorph_bspl

| Parameter | Default | Description |
| --- | --- | --- |
| `--control-spacing` | `3 3 3` | B-spline control point spacing in voxels |
| `--integration-steps` | `7` | Scaling and squaring steps |

#### TransMorph_Bayes

| Parameter | Default | Description |
| --- | --- | --- |
| `--mc-samples` | `8` | Dropout displacement samples averaged in validation/inference |

### Conventional parameters

Conventional testing shares the data/execution options, split selection, `--test-pairs-json`, `--limit`, label/cell-metric options and output directory. It additionally exposes preprocessing and seed flags listed in the learned-training table. These methods do not accept a training checkpoint.

#### NiftyReg

| Parameter | Default | Description |
| --- | --- | --- |
| `--niftyreg-bin` | `$NIFTYREG_BIN or $HOME/software/niftyreg-install-cuda/bin` | NiftyReg executable directory |
| `--platform` | `1` | NiftyReg platform: 0 CPU, 1 CUDA Choices: 0, 1. |
| `--gpu-id` | `0` | NiftyReg CUDA device index |
| `--similarity` | `ssd` | reg_f3d similarity; nmi (reg_f3d default) for multi-modal pairs |
| `--bending-weight` | `0.0002` | reg_f3d bending energy penalty |
| `--levels` | `3` | reg_f3d pyramid levels |
| `--max-iterations` | `300` | reg_f3d iterations per level |

#### SyN

| Parameter | Default | Description |
| --- | --- | --- |
| `--syn-iterations` | `180 80 40` | SyN iterations per multiresolution level |
| `--syn-metric` | `meansquares` | SyN image similarity metric Choices: meansquares, CC, mattes, demons. |
| `--grad-step` | `0.2` | SyN update step |
| `--flow-sigma` | `3.0` | SyN update-field smoothing |
| `--total-sigma` | `0.0` | SyN total-field smoothing |

#### LDDMM

| Parameter | Default | Description |
| --- | --- | --- |
| `--a` | `5.0` | Kernel length scale |
| `--p` | `2` | Kernel exponent |
| `--niter` | `500` | Per-pair optimization iterations |
| `--epsilon` | `0.005` | Gradient descent step |
| `--sigma` | `4.0` | Image matching scale |
| `--sigmaR` | `10.0` | Regularization scale |
| `--nt` | `5` | Velocity time steps |
| `--v-scale` | `1.0` | Velocity grid scale |

#### deedsBCV

| Parameter | Default | Description |
| --- | --- | --- |
| `--deeds-bin` | `$DEEDS_BIN or $HOME/software/deedsBCV` | deedsBCV executable directory |
| `--grid-spacing` | `6 5 4 3 2` | Grid spacing by level |
| `--search-radius` | `6 5 4 3 2` | Search radius by level |
| `--quantisation` | `5 4 3 2 1` | Displacement quantization by level |
| `--regularisation` | `1.6` | deeds regularization strength |
| `--isotropic-spacing` | `Not supplied` | Registration spacing; default: minimum fixed voxel spacing |

Fixed LDDMM optimizer settings inherited from the supplied routine: `do_lddmm=1`, `do_affine=0`, `dtype="float"`, `optimizer="gd"`. Its remaining constructor defaults are recorded in `MODEL_CONFIGURATION_DEFAULTS.json`, together with defaults from the supplied learned model config functions.

### Campaign launcher parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `--root-dir` | `.` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `dataset.json` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `imagesTr` | training-images folder |
| `--masks-dir` | `masksTr` | training-masks folder |
| `--labels-dir` | `labelsTr` | training-labels folder |
| `--val-images-dir` | `imagesVal` | val-images folder |
| `--val-masks-dir` | `masksVal` | val-masks folder |
| `--val-labels-dir` | `labelsVal` | val-labels folder |
| `--test-images-dir` | `imagesTs` | test-images folder |
| `--test-masks-dir` | `masksTs` | test-masks folder |
| `--test-labels-dir` | `labelsTs` | test-labels folder |
| `--cache-dir` | `rigid_cache` | Reusable ANTs rigid cache |
| `--device` | `cuda` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress` / `--no-progress` | `Enabled` | Show progress bars |
| `--prealign` | `none` | Optional ANTs rigid prealignment Choices: none, rigid. |
| `--normalization` | `robust` | Masked network/optimizer input normalization Choices: robust, minmax, zscore, none. |
| `--label-ids-json` | `Not supplied` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--profile-macs` / `--no-profile-macs` | `Enabled` | Count supported-operation GMACs on the first step; no extra model forward |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--all-variants` | `Disabled` | Run every supplied variant once; VoxelMorph is the VxmDense_2 entry |
| `--projects-dir` | `$SCRIPT_DIR` | Directory containing the ten project folders |
| `--models` | `VoxelMorph VoxelMorph-diff CycleMorph MIDIR PVT ViTVNet nnFormer TransMorph TransMorph_diff TransMorph_bspl TransMorph_Bayes NiftyReg SyN LDDMM deedsBCV` | Models/variants in execution order; defaults retain the original campaign Choices: VoxelMorph, VxmDense_1, VxmDense_2, VxmDensex2, VxmDense_huge, VoxelMorph-diff, CycleMorph, MIDIR, PVT, ViTVNet, nnFormer, TransMorph, TransMorph-No-Conv-Skip, TransMorph-No-Trans-Skip, TransMorph-No-Skip, TransMorph-Lrn, TransMorph-Sin, TransMorph-No-RelPosEmbed, TransMorph-Large, TransMorph-Small, TransMorph-Tiny, TransMorph_diff, TransMorph_bspl, TransMorph_Bayes, UTSRMorph, UTSRMorph-Small, UTSRMorph-Large, ModeTv2, ModeTv2-Large, ModeTv2-diff, ModeTv2-diff-Large, OTMorph, GroupMorph, NiftyReg, SyN, LDDMM, deedsBCV. |
| `--phase` | `all` | Training, testing, both, or smoke checks Choices: all, train, test, smoke. |
| `--train-pairs-json` | `Not supplied` | Explicit training pairs |
| `--val-pairs-json` | `Not supplied` | Explicit validation pairs |
| `--test-pairs-json` | `Not supplied` | Explicit testing pairs |
| `--epochs` | `200` | Maximum total training epochs |
| `--patience` | `5` | Early-stopping validation checks |
| `--val-every` | `1` | Validation interval |
| `--batch-size` | `1` | Training batch size |
| `--dice-weight` | `0.0` | Additional soft Dice supervision weight (weakly supervised track); the default 0 is the unsupervised objective |
| `--output-root` | `experiments/baselines` | Campaign parent; one subdirectory per model |
| `--no-resume` | `Not set; automatic resume enabled` | Require fresh training output folders |
| `--no-labels` | `Disabled` | Testing without segmentations; validation still uses labels |
| `--dry-run` | `Disabled` | Print commands without loading models or starting work |
| `--niftyreg-bin` | `Not supplied` | Override the NiftyReg executable directory |
| `--deeds-bin` | `Not supplied` | Override the deedsBCV executable directory |
| `--platform` | `1` | NiftyReg CPU (0) or CUDA (1) Choices: 0, 1. |
| `--gpu-id` | `0` | NiftyReg CUDA device index |

### Saved-output evaluator parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `--inference-dir` | Required | One completed inference run |
| `--output-dir` | New `reevaluation/run_*` under source run | Must be new or empty when explicit |
| `--cell-metrics` / `--no-cell-metrics` | Saved run setting | Optional cell folding |
| `--progress` / `--no-progress` | Enabled | Progress display |

### Smoke-test parameters

Smoke scripts accept the shared data/execution and preprocessing options, `--model` (required in the generic multi-model Python entry), `--train-pairs-json`, `--val-pairs-json`, `--output-dir` (default `experiments/smoke`), `--niftyreg-bin` and `--deeds-bin` (both unset; backend defaults apply). Train/validation/inference limits are fixed at 3/2/2 and one epoch for learned models. Smoke also accepts --variant, --profile-macs/--no-profile-macs and --warmup-steps 2. Its output is nested by variant. The synthetic verifier accepts --model (required), --variant, --device cpu and --shape 32 32 32. See VARIANTS_AND_PROFILING.md for the standalone profiler and its complete defaults.

## Model configuration sources

The base architecture stays in each project’s original `models/` directory or `models.py`. `MODEL_CONFIGURATION_DEFAULTS.json` records configuration assignments and constructor defaults as source expressions; actual checkpoint `config.json` contains resolved architecture values used for a run.

| Project | Architecture source |
| --- | --- |
| VoxelMorph | `models.py`: `VxmDense_1`, `VxmDense_2`, `VxmDensex2`, `VxmDense_huge` |
| VoxelMorph-diff | `models.py`, `VoxelMorphMICCAI2019` |
| MIDIR | `models.py` and `transformation.py` |
| CycleMorph | `models/configs.py`, `models/networks.py` |
| Baseline_Transformers | `model_adapter.py`, model-specific files under `models/` |
| TransMorph | `models/configs_TransMorph*.py` and corresponding network files |
| LDDMM | `torch_lddmm.py`, `LDDMM.__init__` |

## Changes and verification

Every original `data/` file, existing model adapter, loss module, spatial-transform module and model file is preserved byte-for-byte, except one localized compatibility correction in `TransMorph/models/TransMorph_Bayes.py`: remove the constructor’s forced `.cuda()` so the requested device controls placement. No architecture or registration equation was changed by that correction.

The work updated the training/inference orchestration, added shared dataset wrappers outside `data/`, fixed split-folder routing, added resume and early stopping, introduced optional Dice supervision, reused the VoteMorph evaluator, and added train/test/smoke launchers. Native model adapters still supply their original loss terms.
