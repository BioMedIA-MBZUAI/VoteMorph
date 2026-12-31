# Reproducing the paper

The folder `research/` holds the code that produced the results of the paper. It is separate from the installable package and has its own requirements (`research/VoteMorph/requirements-registration.txt`, `research/Baseline_Comparison/requirements-baseline.txt`).

## Data

Each dataset is one folder `<DATASET>_VoteMorph` with this layout:

```
imagesTr/  masksTr/  labelsTr/      training
imagesVal/ masksVal/ labelsVal/     validation
imagesTs/  masksTs/  labelsTs/      test
registration_train.json  registration_val.json  registration_test.json
label_ids_<DATASET>.json  dataset.json
```

An image, its foreground mask and its label map share one file name. The pair files list `{"fixed": ..., "moving": ...}` entries.

| Dataset | Source | Preparation |
| --- | --- | --- |
| OASIS | Learn2Reg release | used as released (160×224×192, 1 mm); 314 / 78 / 19 pairs of consecutive subjects |
| LPBA40 | LONI, delineation space | skull-stripped images cropped from 181×217×181 to 160×192×160; subjects S01–S24 / S25–S30 / S31–S40, all ordered pairs |
| Mindboggle-101 | `t1weighted_brain.MNI152` and `labels.DKT31.manual+aseg.MNI152` | cropped from 182×218×182 to 160×192×160; NKI-RS-22 and NKI-TRT-20 for training and validation, OASIS-TRT-20 for testing |
| Abdomen CT-CT | Learn2Reg | 192×160×256 at 2 mm, clipped to [-300, 300] HU; official validation pairs as the test set |

`research/task_recipes/make_pairs.py` and `make_label_ids.py` write the pair and label files.

## VoteMorph

```bash
cd research
DATA_DIR=/path/to/datasets TRACKS=unsupervised DATASET=OASIS bash task_recipes/run_presets.sh \
    --models votemorph_coarsetofinest_svf --experiments E12 \
    --feature-scale 1 --base-ch 24 --feat-ch 48 --stage-fusion all \
    --coarse-stride 8 --fine-stride 4 --finer-stride 2 \
    --lam-sym 1 --lam-diff 30 --seeds 42
```

Settings per dataset:

| Dataset | Node strides (`--coarse-stride` / `--fine-stride` / `--finer-stride`) | `--lam-diff` | LNCC window |
| --- | --- | --- | --- |
| OASIS | 8 / 4 / 2 | 30 | 9 |
| LPBA40 | 16 / 8 / 4 | 30 | 9 |
| Mindboggle-101 | 8 / 4 / 2 | 10 | 7 |
| Abdomen CT-CT | 16 / 8 / 4 | 5 | 7 |

These values are stored in the released weight files and were read back from them. The LNCC window is set by the recipe of each dataset.

The paper reports the mean over seeds 42, 43 and 44, with the checkpoint of the best validation Dice.

Ablations: `--lam-sym 0` (no symmetric term), `--models votemorph_coarsetofinest_disp --lam-sym 0` (displacement field), `--models votemorph_coarsetofine_svf` and `votemorph_svf` (two levels, one level), `--stage-fusion none` (no lattice fusion), `--experiments E01` (no dense residual head).

## Baselines

```bash
cd research/task_recipes
source baseline_env.sh OASIS /path/to/datasets
TRACKS=unsupervised BL_DETERMINISTIC=TransMorph BL_PROBABILISTIC= bash $RECIPE baselines
```

Five baselines (ModeTv2, GroupMorph, UTSRMorph, TransMatch, and OTMorph) are published by their authors without a license, so their network code is not included here. Download it once from the authors' repositories, at the commits used for the paper, with `python research/Baseline_Comparison/fetch_upstream.py`.

`research/task_recipes/README.md` lists the names of all baselines, and `research/Baseline_Comparison/BASELINE_SETTINGS.md` their settings. The optimization-based methods (SyN, NiftyReg, LDDMM, deedsBCV) call external tools that must be installed separately.

## Result tables

`results/<dataset>.csv` holds the test results of all methods as reported in the paper, and `results/source/` the data behind the tables. `python tools/build_results.py` rebuilds the CSV files.
