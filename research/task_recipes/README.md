# Task recipes

Shell recipes that run VoteMorph and the comparison methods on one dataset with one protocol. The commands that reproduce the paper are in [`docs/reproduce.md`](../../docs/reproduce.md); this page describes the scripts.

| File | Purpose |
| --- | --- |
| `baseline_env.sh` | `source baseline_env.sh <DATASET> [DATA_DIR]` sets the paths and settings of one dataset (OASIS, LPBA40, Mindboggle101, AbdomenCTCT, AbdomenMRCT) and the variable `RECIPE` |
| `brain_inter.sh`, `brain_intra.sh`, `abdomen_ctct.sh`, `abdomen_ctmr.sh` | One recipe per task: `bash $RECIPE {votemorph\|baselines\|conventional\|sweep\|summary\|regsweep\|regsummary\|all}` |
| `common.sh` | Shared functions and defaults of the recipes |
| `run_presets.sh` | Runs the presets of `../VoteMorph/experiments.py` on one dataset: `DATASET=OASIS bash run_presets.sh --models votemorph_coarsetofinest_svf --experiments E12` |
| `make_pairs.py`, `make_label_ids.py` | Write the pair files and the label list of a prepared dataset |
| `summarize_sweep.py` | Table of the best validation Dice of each sweep run, with its folding and smoothness |
| `build_results_excel.py` | Collects every test result of a dataset into one workbook (needs `openpyxl`) |
| `stage_energy.py` | Regularisation energy of each level of a trained model |
| `sync_results.sh` | Optional copy of finished runs to a results store (`RESULTS_SYNC_TARGET`) |

## Running

```bash
cd research/task_recipes
source baseline_env.sh OASIS /path/to/datasets
export DEVICE=cuda:0 TRACKS=unsupervised

GM_MODEL=votemorph_coarsetofinest_svf bash $RECIPE votemorph                 # train, then test
BL_DETERMINISTIC=TransMorph BL_PROBABILISTIC= bash $RECIPE baselines         # one learned baseline
BL_CONVENTIONAL="SyN NiftyReg" bash $RECIPE conventional                     # optimization-based methods
```

Put `DRY_RUN=1` in front of a command to print what it would run. Re-running a line resumes from `last.pt`; a finished run is only tested again. Open a fresh shell for each dataset, because the recipes keep variables that are already exported.

Every learned model is tested on `best.pt`, the epoch with the best validation score. Results are written below `$OUT`:

```text
$OUT/votemorph_v2/<GM_MODEL>/<track>/training/   best.pt, last.pt, history.csv, config.json, training_result.json
$OUT/votemorph_v2/<GM_MODEL>/<track>/testing/    run_*/ with the per-pair table and the summary
$OUT/baselines/<track>/<model>/training/, testing/
$OUT/baselines/conventional/<method>/testing/
```

## Baseline names

| Group | Names |
| --- | --- |
| VoxelMorph family | `VxmDense_1`, `VxmDense_2` (alias `VoxelMorph`), `VoxelMorph-diff` |
| TransMorph family | `TransMorph`, `TransMorph-Tiny`, `TransMorph-Small`, `TransMorph-Large`, `TransMorph_diff`, `TransMorph_bspl`, `TransMorph_Bayes` |
| Other learned methods | `CycleMorph`, `MIDIR`, `ViTVNet`, `PVT`, `nnFormer`, `UTSRMorph`, `UTSRMorph-Small`, `UTSRMorph-Large`, `OTMorph`, `GroupMorph`, `ModeTv2`, `ModeTv2-Large`, `ModeTv2-diff`, `ModeTv2-diff-Large`, `TransMatch`, `GMF` |
| Optimization-based | `SyN`, `NiftyReg`, `LDDMM`, `deedsBCV` |

`BL_DETERMINISTIC` takes the models trained with the shared similarity, `BL_PROBABILISTIC` the two models with their own likelihood (`VoxelMorph-diff`, `TransMorph_diff`), and `BL_CONVENTIONAL` the optimization-based methods. The settings of every baseline and their published sources are in [`../Baseline_Comparison/BASELINE_SETTINGS.md`](../Baseline_Comparison/BASELINE_SETTINGS.md). The network code of ModeTv2, GroupMorph, UTSRMorph, TransMatch, and OTMorph is downloaded with `python ../Baseline_Comparison/fetch_upstream.py`. The optimization-based methods call external tools (ANTs, NiftyReg, deedsBCV) that must be installed separately.
