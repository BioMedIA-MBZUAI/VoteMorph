# Current command-line parameters

Generated from the shipped parsers by `write_parameters_doc.py`. The recipes in `task_recipes/` call the launcher (`run_baselines.py`), which forwards the shared options to every model. Model architecture defaults are defined in configuration files and recorded in each run. `==SUPPRESS==` means an alias leaves the canonical option default unchanged.

## Index

- [launcher run_baselines.py](#launcher-run_baselinespy)
- [training VoxelMorph](#training-voxelmorph)
- [training VxmDense_1](#training-vxmdense_1)
- [training VxmDense_2](#training-vxmdense_2)
- [training VxmDensex2](#training-vxmdensex2)
- [training VxmDense_huge](#training-vxmdense_huge)
- [training VoxelMorph-diff](#training-voxelmorph-diff)
- [training CycleMorph](#training-cyclemorph)
- [training MIDIR](#training-midir)
- [training PVT](#training-pvt)
- [training ViTVNet](#training-vitvnet)
- [training nnFormer](#training-nnformer)
- [training TransMorph](#training-transmorph)
- [training TransMorph-No-Conv-Skip](#training-transmorph-no-conv-skip)
- [training TransMorph-No-Trans-Skip](#training-transmorph-no-trans-skip)
- [training TransMorph-No-Skip](#training-transmorph-no-skip)
- [training TransMorph-Lrn](#training-transmorph-lrn)
- [training TransMorph-Sin](#training-transmorph-sin)
- [training TransMorph-No-RelPosEmbed](#training-transmorph-no-relposembed)
- [training TransMorph-Large](#training-transmorph-large)
- [training TransMorph-Small](#training-transmorph-small)
- [training TransMorph-Tiny](#training-transmorph-tiny)
- [training TransMorph_diff](#training-transmorph_diff)
- [training TransMorph_bspl](#training-transmorph_bspl)
- [training TransMorph_Bayes](#training-transmorph_bayes)
- [training UTSRMorph](#training-utsrmorph)
- [training UTSRMorph-Small](#training-utsrmorph-small)
- [training UTSRMorph-Large](#training-utsrmorph-large)
- [training ModeTv2](#training-modetv2)
- [training ModeTv2-Large](#training-modetv2-large)
- [training ModeTv2-diff](#training-modetv2-diff)
- [training ModeTv2-diff-Large](#training-modetv2-diff-large)
- [training OTMorph](#training-otmorph)
- [training GroupMorph](#training-groupmorph)
- [training TransMatch](#training-transmatch)
- [training GMF](#training-gmf)
- [inference VoxelMorph](#inference-voxelmorph)
- [inference VxmDense_1](#inference-vxmdense_1)
- [inference VxmDense_2](#inference-vxmdense_2)
- [inference VxmDensex2](#inference-vxmdensex2)
- [inference VxmDense_huge](#inference-vxmdense_huge)
- [inference VoxelMorph-diff](#inference-voxelmorph-diff)
- [inference CycleMorph](#inference-cyclemorph)
- [inference MIDIR](#inference-midir)
- [inference PVT](#inference-pvt)
- [inference ViTVNet](#inference-vitvnet)
- [inference nnFormer](#inference-nnformer)
- [inference TransMorph](#inference-transmorph)
- [inference TransMorph-No-Conv-Skip](#inference-transmorph-no-conv-skip)
- [inference TransMorph-No-Trans-Skip](#inference-transmorph-no-trans-skip)
- [inference TransMorph-No-Skip](#inference-transmorph-no-skip)
- [inference TransMorph-Lrn](#inference-transmorph-lrn)
- [inference TransMorph-Sin](#inference-transmorph-sin)
- [inference TransMorph-No-RelPosEmbed](#inference-transmorph-no-relposembed)
- [inference TransMorph-Large](#inference-transmorph-large)
- [inference TransMorph-Small](#inference-transmorph-small)
- [inference TransMorph-Tiny](#inference-transmorph-tiny)
- [inference TransMorph_diff](#inference-transmorph_diff)
- [inference TransMorph_bspl](#inference-transmorph_bspl)
- [inference TransMorph_Bayes](#inference-transmorph_bayes)
- [inference UTSRMorph](#inference-utsrmorph)
- [inference UTSRMorph-Small](#inference-utsrmorph-small)
- [inference UTSRMorph-Large](#inference-utsrmorph-large)
- [inference ModeTv2](#inference-modetv2)
- [inference ModeTv2-Large](#inference-modetv2-large)
- [inference ModeTv2-diff](#inference-modetv2-diff)
- [inference ModeTv2-diff-Large](#inference-modetv2-diff-large)
- [inference OTMorph](#inference-otmorph)
- [inference GroupMorph](#inference-groupmorph)
- [inference TransMatch](#inference-transmatch)
- [inference GMF](#inference-gmf)
- [inference NiftyReg](#inference-niftyreg)
- [inference SyN](#inference-syn)
- [inference LDDMM](#inference-lddmm)
- [inference deedsBCV](#inference-deedsbcv)
- [benchmark](#benchmark)

## launcher run_baselines.py

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--all-variants` | `false` | Run every supplied variant once; VoxelMorph is the VxmDense_2 entry |
| `--projects-dir` | `"/path/to/VoteMorph/research/Baseline_Comparison"` | Directory containing the project folders |
| `--models` | `["VoxelMorph", "VoxelMorph-diff", "CycleMorph", "MIDIR", "PVT", "ViTVNet", "nnFormer", "TransMorph", "TransMorph_diff", "TransMorph_bspl", "TransMorph_Bayes", "NiftyReg", "SyN", "LDDMM", "deedsBCV"]` | ['VoxelMorph', 'VxmDense_1', 'VxmDense_2', 'VxmDensex2', 'VxmDense_huge', 'VoxelMorph-diff', 'CycleMorph', 'MIDIR', 'PVT', 'ViTVNet', 'nnFormer', 'TransMorph', 'TransMorph-No-Conv-Skip', 'TransMorph-No-Trans-Skip', 'TransMorph-No-Skip', 'TransMorph-Lrn', 'TransMorph-Sin', 'TransMorph-No-RelPosEmbed', 'TransMorph-Large', 'TransMorph-Small', 'TransMorph-Tiny', 'TransMorph_diff', 'TransMorph_bspl', 'TransMorph_Bayes', 'UTSRMorph', 'UTSRMorph-Small', 'UTSRMorph-Large', 'ModeTv2', 'ModeTv2-Large', 'ModeTv2-diff', 'ModeTv2-diff-Large', 'OTMorph', 'GroupMorph', 'TransMatch', 'GMF', 'NiftyReg', 'SyN', 'LDDMM', 'deedsBCV']; Models/variants in execution order; defaults retain the original campaign |
| `--phase` | `"all"` | ['all', 'train', 'test', 'smoke']; Training, testing, both, or smoke checks |
| `--train-pairs-json` | `null` | Explicit training pairs |
| `--val-pairs-json` | `null` | Explicit validation pairs |
| `--test-pairs-json` | `null` | Explicit testing pairs; with several files each gets its own testing_<file stem> folder |
| `--epochs` | `200` | Maximum total training epochs |
| `--patience` | `10` | Early-stopping validation checks |
| `--cell-metrics`, `--no-cell-metrics` | `true` | Compute the six-tetrahedron cell folding metric when testing (default: True) |
| `--val-every` | `1` | Validation interval |
| `--batch-size` | `1` | Training batch size |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional soft Dice supervision weight (weakly supervised track); the default 0 is the unsupervised objective |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity for every learned model; mse is the original objective |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term |
| `--smooth-weight` | `null` | Override every learned model smoothness weight; omitted keeps each native default |
| `--model-lr` | `[]` | Learning rate for one model only (repeatable), e.g. UTSRMorph=0.0002 |
| `--model-smooth-weight` | `[]` | Smoothness weight for one model only (repeatable); overrides --smooth-weight for it |
| `--syn-metric` | `null` | ['meansquares', 'CC', 'mattes', 'demons']; Override the SyN similarity metric; omitted keeps its default |
| `--niftyreg-flags` | `""` | Extra flags for the niftyreg test command, one quoted string (e.g. task-specific published settings) |
| `--syn-flags` | `""` | Extra flags for the syn test command, one quoted string (e.g. task-specific published settings) |
| `--lddmm-flags` | `""` | Extra flags for the lddmm test command, one quoted string (e.g. task-specific published settings) |
| `--deeds-flags` | `""` | Extra flags for the deeds test command, one quoted string (e.g. task-specific published settings) |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight |
| `--lncc-window` | `9` | LNCC window for lncc/hybrid |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--output-root` | `"experiments/baselines"` | Campaign parent; one subdirectory per model |
| `--no-resume` | `false` | Require fresh training output folders |
| `--no-labels` | `false` | Testing without segmentations; validation is controlled separately by --validation-labels |
| `--dry-run` | `false` | Print commands without loading models or starting work |
| `--niftyreg-bin` | `null` | Override the NiftyReg executable directory |
| `--deeds-bin` | `null` | Override the deedsBCV executable directory |
| `--platform` | `1` | [0, 1]; NiftyReg CPU (0) or CUDA (1) |
| `--gpu-id` | `0` | NiftyReg CUDA device index |

## training VoxelMorph

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['VxmDense_1', 'VxmDense_2', 'VxmDensex2', 'VxmDense_huge']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training VxmDense_1

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['VxmDense_1']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training VxmDense_2

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['VxmDense_2']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training VxmDensex2

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['VxmDensex2']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training VxmDense_huge

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['VxmDense_huge']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training VoxelMorph-diff

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--image-sigma` | `0.01` | Probabilistic image likelihood scale |
| `--prior-lambda` | `10.0` | Probabilistic variance prior weight |
| `--prior-lambda-mean` | `10.0` | Probabilistic mean prior weight |
| `--integration-steps` | `7` | Scaling and squaring steps |
| `--variant` | `null` | ['VoxelMorph-diff']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training CycleMorph

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0002` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--cycle-weight` | `0.1` | Cycle reconstruction loss weight |
| `--identity-weight` | `0.5` | Identity reconstruction loss weight |
| `--variant` | `null` | ['CycleMorph']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training MIDIR

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--control-spacing` | `[3, 3, 3]` | B-spline control point spacing in voxels |
| `--integration-steps` | `7` | Scaling and squaring steps |
| `--variant` | `null` | ['MIDIR']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training PVT

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['PVT']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training ViTVNet

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['ViTVNet']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training nnFormer

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['nnFormer']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training TransMorph

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['TransMorph', 'TransMorph-No-Conv-Skip', 'TransMorph-No-Trans-Skip', 'TransMorph-No-Skip', 'TransMorph-Lrn', 'TransMorph-Sin', 'TransMorph-No-RelPosEmbed', 'TransMorph-Large', 'TransMorph-Small', 'TransMorph-Tiny']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training TransMorph-No-Conv-Skip

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['TransMorph-No-Conv-Skip']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training TransMorph-No-Trans-Skip

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['TransMorph-No-Trans-Skip']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training TransMorph-No-Skip

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['TransMorph-No-Skip']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training TransMorph-Lrn

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['TransMorph-Lrn']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training TransMorph-Sin

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['TransMorph-Sin']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training TransMorph-No-RelPosEmbed

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['TransMorph-No-RelPosEmbed']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training TransMorph-Large

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['TransMorph-Large']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training TransMorph-Small

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['TransMorph-Small']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training TransMorph-Tiny

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['TransMorph-Tiny']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training TransMorph_diff

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--image-sigma` | `0.01` | Probabilistic image likelihood scale |
| `--prior-lambda` | `10.0` | Probabilistic variance prior weight |
| `--prior-lambda-mean` | `10.0` | Probabilistic mean prior weight |
| `--integration-steps` | `7` | Scaling and squaring steps |
| `--variant` | `null` | ['TransMorph_diff']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training TransMorph_bspl

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--control-spacing` | `[3, 3, 3]` | B-spline control point spacing in voxels |
| `--integration-steps` | `7` | Scaling and squaring steps |
| `--variant` | `null` | ['TransMorph_bspl']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training TransMorph_Bayes

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--mc-samples` | `8` | Dropout displacement samples averaged in validation/inference |
| `--variant` | `null` | ['TransMorph_Bayes']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training UTSRMorph

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['UTSRMorph', 'UTSRMorph-Small', 'UTSRMorph-Large']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training UTSRMorph-Small

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['UTSRMorph-Small']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training UTSRMorph-Large

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['UTSRMorph-Large']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training ModeTv2

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['ModeTv2', 'ModeTv2-Large', 'ModeTv2-diff', 'ModeTv2-diff-Large']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training ModeTv2-Large

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['ModeTv2-Large']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training ModeTv2-diff

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['ModeTv2-diff']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training ModeTv2-diff-Large

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['ModeTv2-diff-Large']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training OTMorph

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0002` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--ot-alpha` | `10.0` | Weight of the registration loss against the optimal-transport loss |
| `--ot-steps` | `100` | Training iterations per update of the transport critic |
| `--variant` | `null` | ['OTMorph']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training GroupMorph

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['GroupMorph']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training TransMatch

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0004` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['TransMatch']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## training GMF

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--train-pairs-json` | `null` | Explicit registration_train JSON or plain pair list |
| `--val-pairs-json` | `null` | Explicit registration_val JSON or plain pair list |
| `--train-ratio` | `1.0` | Fraction of ordered training pairs retained |
| `--train-limit` | `null` | Use the first N training pairs |
| `--val-limit` | `null` | Use the first N validation pairs |
| `--epochs` | `200` | Maximum total epochs, including completed epochs on resume |
| `--batch-size` | `1` | Training batch size |
| `--lr` | `0.0001` | Initial learning rate |
| `--smooth-weight` | `0.02` | Native smoothness loss weight; unused by probabilistic variants |
| `--sim-loss` | `"mse"` | ['mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind']; Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind |
| `--sim-weight` | `1.0` | Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse |
| `--sim-alpha` | `0.5` | Hybrid LNCC weight in [0,1]; MSE gets 1-alpha |
| `--lncc-window` | `9` | Positive odd LNCC window length for lncc/hybrid |
| `--dice-weight`, `--lam-dice` | `0.0` | Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective |
| `--dice-chunk-size` | `4` | Foreground labels warped per Dice chunk |
| `--val-every` | `1` | Validate every N epochs and at the last epoch |
| `--patience` | `10` | Consecutive validation checks without improvement; 0 disables early stopping |
| `--scheduler` | `"plateau"` | ['plateau', 'none'] |
| `--scheduler-patience` | `3` | Bad validation checks before the following check reduces LR |
| `--scheduler-factor` | `0.5` |  |
| `--scheduler-cooldown` | `2` |  |
| `--min-lr` | `1e-06` |  |
| `--min-delta` | `0.0001` | Absolute improvement threshold for scheduler and early stopping |
| `--lr-grace` | `2` | Validation checks allowed after the last LR reduction before stopping |
| `--monitor` | `"auto"` | ['auto', 'dice', 'loss'] |
| `--validation-labels` | `"auto"` | ['auto', 'yes', 'no'] |
| `--experiment-id` | `null` |  |
| `--experiment-description` | `null` |  |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--resume` | `"auto"` | auto resumes output-dir/last.pt; or provide a checkpoint path |
| `--no-resume` | `null` | Require a fresh output directory |
| `--output-dir` | `null` | Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved) |
| `--variant` | `null` | ['GMF']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |

## inference VoxelMorph

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['VxmDense_1', 'VxmDense_2', 'VxmDensex2', 'VxmDense_huge']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference VxmDense_1

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['VxmDense_1']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference VxmDense_2

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['VxmDense_2']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference VxmDensex2

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['VxmDensex2']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference VxmDense_huge

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['VxmDense_huge']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference VoxelMorph-diff

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['VoxelMorph-diff']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference CycleMorph

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['CycleMorph']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference MIDIR

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['MIDIR']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference PVT

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['PVT']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference ViTVNet

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['ViTVNet']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference nnFormer

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['nnFormer']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference TransMorph

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['TransMorph', 'TransMorph-No-Conv-Skip', 'TransMorph-No-Trans-Skip', 'TransMorph-No-Skip', 'TransMorph-Lrn', 'TransMorph-Sin', 'TransMorph-No-RelPosEmbed', 'TransMorph-Large', 'TransMorph-Small', 'TransMorph-Tiny']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference TransMorph-No-Conv-Skip

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['TransMorph-No-Conv-Skip']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference TransMorph-No-Trans-Skip

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['TransMorph-No-Trans-Skip']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference TransMorph-No-Skip

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['TransMorph-No-Skip']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference TransMorph-Lrn

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['TransMorph-Lrn']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference TransMorph-Sin

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['TransMorph-Sin']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference TransMorph-No-RelPosEmbed

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['TransMorph-No-RelPosEmbed']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference TransMorph-Large

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['TransMorph-Large']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference TransMorph-Small

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['TransMorph-Small']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference TransMorph-Tiny

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['TransMorph-Tiny']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference TransMorph_diff

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['TransMorph_diff']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference TransMorph_bspl

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['TransMorph_bspl']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference TransMorph_Bayes

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['TransMorph_Bayes']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference UTSRMorph

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['UTSRMorph', 'UTSRMorph-Small', 'UTSRMorph-Large']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference UTSRMorph-Small

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['UTSRMorph-Small']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference UTSRMorph-Large

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['UTSRMorph-Large']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference ModeTv2

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['ModeTv2', 'ModeTv2-Large', 'ModeTv2-diff', 'ModeTv2-diff-Large']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference ModeTv2-Large

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['ModeTv2-Large']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference ModeTv2-diff

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['ModeTv2-diff']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference ModeTv2-diff-Large

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['ModeTv2-diff-Large']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference OTMorph

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['OTMorph']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference GroupMorph

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['GroupMorph']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference TransMatch

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['TransMatch']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference GMF

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `null` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--variant` | `null` | ['GMF']; Exact supplied architecture; training uses entry default, testing restores checkpoint |
| `--output-root` | `"experiments"` | Parent of automatic variant/training or variant/testing folders |
| `--profile-macs`, `--no-profile-macs` | `true` | Count supported-operation GMACs on the first step; no extra model forward (default: True) |
| `--warmup-steps` | `2` | Untimed prediction passes before testing timing |
| `--checkpoint` | `null` | Own model training/best.pt checkpoint |
| `--allow-training-subjects` | `false` | Allow diagnostic evaluation on training subjects |

## inference NiftyReg

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `"experiments/NiftyReg/testing"` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--niftyreg-bin` | `"/path/to/software/niftyreg-install-cuda/bin"` | NiftyReg executable directory |
| `--platform` | `1` | [0, 1]; NiftyReg platform: 0 CPU, 1 CUDA |
| `--gpu-id` | `0` | NiftyReg CUDA device index |
| `--similarity` | `"ssd"` | ['ssd', 'nmi']; reg_f3d similarity; nmi (reg_f3d default) for multi-modal pairs |
| `--bending-weight` | `0.0002` | reg_f3d bending energy penalty |
| `--levels` | `3` | reg_f3d pyramid levels |
| `--max-iterations` | `300` | reg_f3d iterations per level |

## inference SyN

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `"experiments/SyN/testing"` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--syn-iterations` | `[180, 80, 40]` | SyN iterations per multiresolution level |
| `--syn-metric` | `"meansquares"` | ['meansquares', 'CC', 'mattes', 'demons']; SyN image similarity metric |
| `--grad-step` | `0.2` | SyN update step |
| `--flow-sigma` | `3.0` | SyN update-field smoothing |
| `--total-sigma` | `0.0` | SyN total-field smoothing |

## inference LDDMM

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `"experiments/LDDMM/testing"` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--a` | `5.0` | Kernel length scale |
| `--p` | `2` | Kernel exponent |
| `--niter` | `500` | Per-pair optimization iterations |
| `--epsilon` | `0.005` | Gradient descent step |
| `--sigma` | `4.0` | Image matching scale |
| `--sigmaR` | `10.0` | Regularization scale |
| `--nt` | `5` | Velocity time steps |
| `--v-scale` | `1.0` | Velocity grid scale |
| `--intensity-scale` | `255.0` | Multiply the [0, 1] images before LDDMM: sigma and epsilon are in 8-bit intensity units; at 1 the velocity never moves |

## inference deedsBCV

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` | Dataset root; relative image folders are resolved here |
| `--dataset-json` | `"dataset.json"` | Fallback manifest containing registration_train/val/test |
| `--images-dir` | `"imagesTr"` | training-images folder |
| `--masks-dir` | `"masksTr"` | training-masks folder |
| `--labels-dir` | `"labelsTr"` | training-labels folder |
| `--val-images-dir` | `"imagesVal"` | val-images folder |
| `--val-masks-dir` | `"masksVal"` | val-masks folder |
| `--val-labels-dir` | `"labelsVal"` | val-labels folder |
| `--test-images-dir` | `"imagesTs"` | test-images folder |
| `--test-masks-dir` | `"masksTs"` | test-masks folder |
| `--test-labels-dir` | `"labelsTs"` | test-labels folder |
| `--cache-dir` | `"rigid_cache"` | Reusable ANTs rigid cache |
| `--device` | `"cuda"` | Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU |
| `--workers` | `0` | DataLoader workers |
| `--threads` | `4` | CPU/ITK/OpenMP threads per process |
| `--progress`, `--no-progress` | `true` | Show progress bars (default: True) |
| `--split` | `"test"` | ['train', 'val', 'test']; Select manifest key and image folders |
| `--test-pairs-json`, `--pairs-json` | `null` | Explicit pairs JSON for the selected split |
| `--limit` | `null` | Evaluate the first N pairs |
| `--labels`, `--no-labels` | `true` | Read segmentation labels and compute label metrics (default: True) |
| `--cell-metrics`, `--no-cell-metrics` | `false` | Compute the optional six-tetrahedron cell folding metric (default: False) |
| `--output-dir` | `"experiments/deedsBCV/testing"` | Parent for a new run_*; learned default: output-root/checkpoint-variant/testing |
| `--prealign` | `"none"` | ['none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch']; Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py) |
| `--normalization` | `"robust"` | ['robust', 'minmax', 'zscore', 'none']; Masked network/optimizer input normalization |
| `--label-ids-json` | `null` | JSON list of original label IDs, beginning with background 0 |
| `--seed` | `42` | Random seed |
| `--deeds-bin` | `"/path/to/software/deedsBCV"` | deedsBCV executable directory |
| `--grid-spacing` | `[6, 5, 4, 3, 2]` | Grid spacing by level |
| `--search-radius` | `[6, 5, 4, 3, 2]` | Search radius by level |
| `--quantisation` | `[5, 4, 3, 2, 1]` | Displacement quantization by level |
| `--regularisation` | `1.6` | deeds regularization strength |
| `--isotropic-spacing` | `null` | Registration spacing; default: minimum fixed voxel spacing |

## benchmark

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--model` | `null` |  |
| `--variant` | `null` |  |
| `--experiment` | `null` |  |
| `--shape` | `[64, 64, 64]` |  |
| `--device` | `"cuda"` |  |
| `--precision` | `"float32"` | ['float32', 'float16', 'bfloat16'] |
| `--batch-size` | `1` |  |
| `--warmup` | `2` |  |
| `--repeats` | `10` |  |
| `--threads` | `4` |  |
| `--seed` | `42` |  |
| `--dice-weight` | `2.0` |  |
| `--phase` | `"both"` | ['inference', 'training', 'both'] |
| `--output-dir` | `"experiments/benchmarks"` |  |
| `--checkpoint` | `null` | Optional trained checkpoint, including architecture configuration |
| `--evaluation-report` | `null` | Attach measured end-to-end timing from a *-summary.json |
| `--profile-macs`, `--no-profile-macs` | `true` |  |
| `--niftyreg-bin` | `null` |  |
| `--deeds-bin` | `null` |  |
