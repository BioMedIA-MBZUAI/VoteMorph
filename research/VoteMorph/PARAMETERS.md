# Current command-line parameters

Generated from the shipped parsers by `write_parameters_doc.py`. The recipes in `task_recipes/` call `train_<model>.py` and `infer_<model>.py`, which use the training and inference parsers; the E01-E23 presets use `run_experiments.py`. Model architecture defaults are defined in configuration files and recorded in each run. `==SUPPRESS==` means an alias leaves the canonical option default unchanged.

## Index

- [training](#training)
- [inference](#inference)
- [experiment launcher run_experiments.py](#experiment-launcher-run_experimentspy)
- [benchmark](#benchmark)

## training

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--model` | `"votemorph_svf"` | ['votemorph_disp', 'votemorph_svf', 'votemorph_coarsetofine_disp', 'votemorph_coarsetofine_svf', 'votemorph_coarsetofinest_disp', 'votemorph_coarsetofinest_svf'] |
| `--root-dir` | `"."` |  |
| `--images-dir` | `"imagesTr"` |  |
| `--masks-dir` | `"masksTr"` |  |
| `--labels-dir` | `"labelsTr"` |  |
| `--val-images-dir` | `"imagesVal"` |  |
| `--val-masks-dir` | `"masksVal"` |  |
| `--val-labels-dir` | `"labelsVal"` |  |
| `--dataset-json` | `"dataset.json"` |  |
| `--cache-dir` | `"rigid_cache"` |  |
| `--device` | `"cuda"` |  |
| `--workers` | `4` | Data-loading processes; loading then overlaps the GPU step. 0 loads in the training process. The data are the same either way |
| `--threads` | `4` |  |
| `--precision` | `"auto"` | ['auto', 'float32', 'float16', 'bfloat16'] |
| `--progress`, `--no-progress` | `true` |  |
| `--progress-interval` | `1.0` | Minimum seconds between terminal progress updates; logs use at least 30 seconds |
| `--feat-ch` | `32` |  |
| `--base-ch` | `24` |  |
| `--depth` | `4` |  |
| `--heads` | `4` |  |
| `--norm` | `"instance"` |  |
| `--use-fpn`, `--no-use-fpn` | `true` |  |
| `--feature-mode` | `"dense"` |  |
| `--feature-scale` | `1` |  |
| `--fine-stride` | `4` |  |
| `--coarse-stride` | `8` |  |
| `--finer-stride` | `2` |  |
| `--fine-k` | `64` |  |
| `--coarse-k` | `32` |  |
| `--finer-k` | `32` |  |
| `--cross-connectivity` | `"knn"` |  |
| `--dense-key-stride` | `32` |  |
| `--dense-levels` | `"first"` |  |
| `--dense-max-keys` | `4096` |  |
| `--attention-edge-budget` | `2097152` |  |
| `--edge-mode` | `"knn"` |  |
| `--edge-radius` | `16.0` |  |
| `--use-mm`, `--no-use-mm` | `false` |  |
| `--query-chunk` | `32768` |  |
| `--feature-checkpoint`, `--no-feature-checkpoint` | `true` |  |
| `--attention-checkpoint`, `--no-attention-checkpoint` | `true` |  |
| `--geometry-checkpoint`, `--no-geometry-checkpoint` | `true` |  |
| `--position-bias` | `"mlp"` |  |
| `--position-hidden` | `16` |  |
| `--normalize-position`, `--no-normalize-position` | `false` |  |
| `--mask-attention`, `--no-mask-attention` | `false` |  |
| `--match-uncertainty`, `--no-match-uncertainty` | `false` |  |
| `--head-offsets` | `"per_head"` |  |
| `--head-hidden` | `64` |  |
| `--match-rounds` | `1` |  |
| `--separate-heads`, `--no-separate-heads` | `false` |  |
| `--head-inputs` | `"all"` |  |
| `--head-scale-output`, `--no-head-scale-output` | `false` |  |
| `--coarse-scores` | `"qk"` |  |
| `--coarse-dropout` | `0.0` |  |
| `--head-mode` | `"mlp"` |  |
| `--stage-fusion` | `"none"` |  |
| `--fusion-ch` | `32` |  |
| `--coarsest-stage`, `--no-coarsest-stage` | `false` |  |
| `--coarsest-stride` | `16` |  |
| `--coarsest-k` | `32` |  |
| `--coarsest-intra-k` | `0` |  |
| `--separate-attention`, `--no-separate-attention` | `false` |  |
| `--intra-gnn` | `"none"` |  |
| `--gnn-branches` | `"both"` |  |
| `--share-gnn`, `--no-share-gnn` | `false` |  |
| `--gnn-per-level`, `--no-gnn-per-level` | `true` |  |
| `--gnn-depth` | `2` |  |
| `--gnn-norm`, `--no-gnn-norm` | `false` |  |
| `--gnn-residual-scale` | `1.0` |  |
| `--gnn-learnable-scale`, `--no-gnn-learnable-scale` | `false` |  |
| `--gnn-geometry`, `--no-gnn-geometry` | `true` |  |
| `--intra-k` | `32` |  |
| `--coarse-intra-k` | `0` |  |
| `--fine-intra-k` | `0` |  |
| `--finer-intra-k` | `0` |  |
| `--finest-intra-k` | `0` |  |
| `--interpolator` | `"bspline"` |  |
| `--finer-interpolator` | `"bspline"` |  |
| `--finest-stage`, `--no-finest-stage` | `false` |  |
| `--finest-k` | `8` |  |
| `--refine-head` | `"none"` |  |
| `--refine-ch` | `16` |  |
| `--refine-rounds` | `1` |  |
| `--refine-share`, `--no-refine-share` | `true` |  |
| `--rbf-k` | `16` |  |
| `--rbf-sigma` | `6.0` |  |
| `--svf-steps` | `7` |  |
| `--max-node-magnitude` | `0.0` |  |
| `--sim-loss` | `"lncc"` |  |
| `--sim-alpha` | `0.5` |  |
| `--lncc-window` | `9` |  |
| `--lncc-windows` | `""` |  |
| `--lam-sim` | `1.0` |  |
| `--lam-aux-sim` | `0.25` |  |
| `--aux-sim-scale` | `2` |  |
| `--lam-diff` | `0.01` |  |
| `--lam-bend` | `0.01` |  |
| `--stage-reg-weights` | `"1,1,1"` |  |
| `--physical-regularization`, `--no-physical-regularization` | `false` |  |
| `--lam-jac` | `0.02` |  |
| `--lam-cell-jac` | `0.0` |  |
| `--jac-margin` | `0.0` |  |
| `--jac-loss` | `"all"` |  |
| `--lam-cap` | `0.005` |  |
| `--lam-dice` | `2.0` |  |
| `--dice-loss` | `"hybrid"` |  |
| `--dice-w-coarse` | `0.6` |  |
| `--dice-w-fine` | `1.0` |  |
| `--dice-w-finer` | `1.0` |  |
| `--dice-w-finest` | `1.0` |  |
| `--dice-w-refine` | `1.0` |  |
| `--dice-chunk` | `4` |  |
| `--mask-similarity`, `--no-mask-similarity` | `true` |  |
| `--checkpoint`, `--no-checkpoint` | `true` |  |
| `--lam-inverse` | `0.0` |  |
| `--lam-sym` | `0.0` |  |
| `--inverse-mode` | `"displacement"` |  |
| `--inverse-border` | `2` |  |
| `--profile-macs`, `--no-profile-macs` | `true` |  |
| `--train-pairs-json` | `null` |  |
| `--val-pairs-json` | `null` |  |
| `--train-pair-source` | `"registration_train"` | ['adjacent', 'registration_train'] |
| `--train-ratio` | `1.0` |  |
| `--train-limit` | `null` |  |
| `--val-limit` | `null` |  |
| `--prealign` | `"rigid"` | ['rigid', 'none', 'deeds_affine', 'deeds_affine_zsearch']; ANTs rigid, none (one grid), deeds linearBCV affine, or the same with a head-to-foot start search (deeds_affine.py) |
| `--normalization` | `"none"` | ['none', 'minmax', 'robust', 'zscore'] |
| `--seed` | `42` |  |
| `--epochs` | `200` |  |
| `--batch-size` | `1` |  |
| `--lr` | `0.0003` |  |
| `--weight-decay` | `1e-05` |  |
| `--grad-clip` | `1.0` |  |
| `--val-every` | `1` |  |
| `--save-every` | `10` |  |
| `--patience` | `10` |  |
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
| `--dice-weight` | `"==SUPPRESS=="` | Alias for --lam-dice; zero disables training segmentation supervision |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--label-ids-json` | `null` |  |
| `--cell-metrics`, `--no-cell-metrics` | `false` |  |
| `--train-metrics`, `--no-train-metrics` | `false` |  |
| `--augment`, `--no-augment` | `false` | Training augmentation on the GPU: the same random flips and small affine for both images, masks and labels; independent gamma and bias field per image (default: False) |
| `--augment-strength` | `1.0` | Scales every augmentation range (1 = up to 5 degrees, scale within 0.95-1.05, gamma exp(+-0.3), bias field sd 0.1) |
| `--resume` | `"auto"` |  |
| `--no-resume` | `null` |  |
| `--output-dir` | `null` |  |

## inference

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--root-dir` | `"."` |  |
| `--images-dir` | `"imagesTr"` |  |
| `--masks-dir` | `"masksTr"` |  |
| `--labels-dir` | `"labelsTr"` |  |
| `--val-images-dir` | `"imagesVal"` |  |
| `--val-masks-dir` | `"masksVal"` |  |
| `--val-labels-dir` | `"labelsVal"` |  |
| `--dataset-json` | `"dataset.json"` |  |
| `--cache-dir` | `"rigid_cache"` |  |
| `--device` | `"cuda"` |  |
| `--workers` | `4` | Data-loading processes; loading then overlaps the GPU step. 0 loads in the training process. The data are the same either way |
| `--threads` | `4` |  |
| `--precision` | `"auto"` | ['auto', 'float32', 'float16', 'bfloat16'] |
| `--progress`, `--no-progress` | `true` |  |
| `--progress-interval` | `1.0` | Minimum seconds between terminal progress updates; logs use at least 30 seconds |
| `--checkpoint` | `null` |  |
| `--warmup-steps` | `2` |  |
| `--profile-macs`, `--no-profile-macs` | `true` |  |
| `--model` | `null` | ['votemorph_disp', 'votemorph_svf', 'votemorph_coarsetofine_disp', 'votemorph_coarsetofine_svf', 'votemorph_coarsetofinest_disp', 'votemorph_coarsetofinest_svf'] |
| `--split` | `null` | ['val', 'test', 'train']; Default: val, or test when --test-pairs-json is supplied |
| `--pairs-json` | `null` | Pair manifest for the selected split |
| `--test-pairs-json` | `null` | Test pair manifest; selects --split test automatically |
| `--limit` | `null` |  |
| `--output-dir` | `null` |  |
| `--without-labels` | `false` |  |
| `--allow-training-subjects` | `false` |  |
| `--query-chunk` | `null` |  |
| `--symmetric` | `false` | Symmetric inference (SVF models): average the forward field with the exact inverse of the reverse (fixed-to-moving) prediction; two network passes per pair |
| `--cell-metrics`, `--no-cell-metrics` | `null` |  |
| `--test-images-dir` | `"imagesTs"` |  |
| `--test-masks-dir` | `"masksTs"` |  |
| `--test-labels-dir` | `"labelsTs"` |  |

## experiment launcher run_experiments.py

| Argument(s) | Default | Choices / meaning |
|---|---|---|
| `--model` | `"votemorph_svf"` | ['votemorph_disp', 'votemorph_svf', 'votemorph_coarsetofine_disp', 'votemorph_coarsetofine_svf', 'votemorph_coarsetofinest_disp', 'votemorph_coarsetofinest_svf'] |
| `--root-dir` | `"."` |  |
| `--images-dir` | `"imagesTr"` |  |
| `--masks-dir` | `"masksTr"` |  |
| `--labels-dir` | `"labelsTr"` |  |
| `--val-images-dir` | `"imagesVal"` |  |
| `--val-masks-dir` | `"masksVal"` |  |
| `--val-labels-dir` | `"labelsVal"` |  |
| `--dataset-json` | `"dataset.json"` |  |
| `--cache-dir` | `"rigid_cache"` |  |
| `--device` | `"cuda"` |  |
| `--workers` | `4` | Data-loading processes; loading then overlaps the GPU step. 0 loads in the training process. The data are the same either way |
| `--threads` | `4` |  |
| `--precision` | `"auto"` | ['auto', 'float32', 'float16', 'bfloat16'] |
| `--progress`, `--no-progress` | `true` |  |
| `--progress-interval` | `1.0` | Minimum seconds between terminal progress updates; logs use at least 30 seconds |
| `--feat-ch` | `32` |  |
| `--base-ch` | `16` |  |
| `--depth` | `4` |  |
| `--heads` | `4` |  |
| `--norm` | `"group"` |  |
| `--use-fpn`, `--no-use-fpn` | `true` |  |
| `--feature-mode` | `"dense"` |  |
| `--feature-scale` | `2` |  |
| `--fine-stride` | `4` |  |
| `--coarse-stride` | `8` |  |
| `--finer-stride` | `2` |  |
| `--fine-k` | `64` |  |
| `--coarse-k` | `32` |  |
| `--finer-k` | `32` |  |
| `--cross-connectivity` | `"knn"` |  |
| `--dense-key-stride` | `32` |  |
| `--dense-levels` | `"first"` |  |
| `--dense-max-keys` | `4096` |  |
| `--attention-edge-budget` | `2097152` |  |
| `--edge-mode` | `"knn"` |  |
| `--edge-radius` | `16.0` |  |
| `--use-mm`, `--no-use-mm` | `false` |  |
| `--query-chunk` | `32768` |  |
| `--feature-checkpoint`, `--no-feature-checkpoint` | `true` |  |
| `--attention-checkpoint`, `--no-attention-checkpoint` | `true` |  |
| `--geometry-checkpoint`, `--no-geometry-checkpoint` | `true` |  |
| `--position-bias` | `"mlp"` |  |
| `--position-hidden` | `16` |  |
| `--normalize-position`, `--no-normalize-position` | `false` |  |
| `--mask-attention`, `--no-mask-attention` | `false` |  |
| `--match-uncertainty`, `--no-match-uncertainty` | `false` |  |
| `--head-offsets` | `"per_head"` |  |
| `--head-hidden` | `64` |  |
| `--match-rounds` | `1` |  |
| `--separate-heads`, `--no-separate-heads` | `false` |  |
| `--head-inputs` | `"all"` |  |
| `--head-scale-output`, `--no-head-scale-output` | `false` |  |
| `--coarse-scores` | `"qk"` |  |
| `--coarse-dropout` | `0.0` |  |
| `--head-mode` | `"mlp"` |  |
| `--stage-fusion` | `"none"` |  |
| `--fusion-ch` | `32` |  |
| `--coarsest-stage`, `--no-coarsest-stage` | `false` |  |
| `--coarsest-stride` | `16` |  |
| `--coarsest-k` | `32` |  |
| `--coarsest-intra-k` | `0` |  |
| `--separate-attention`, `--no-separate-attention` | `false` |  |
| `--intra-gnn` | `"none"` |  |
| `--gnn-branches` | `"both"` |  |
| `--share-gnn`, `--no-share-gnn` | `false` |  |
| `--gnn-per-level`, `--no-gnn-per-level` | `true` |  |
| `--gnn-depth` | `2` |  |
| `--gnn-norm`, `--no-gnn-norm` | `false` |  |
| `--gnn-residual-scale` | `1.0` |  |
| `--gnn-learnable-scale`, `--no-gnn-learnable-scale` | `false` |  |
| `--gnn-geometry`, `--no-gnn-geometry` | `true` |  |
| `--intra-k` | `32` |  |
| `--coarse-intra-k` | `0` |  |
| `--fine-intra-k` | `0` |  |
| `--finer-intra-k` | `0` |  |
| `--finest-intra-k` | `0` |  |
| `--interpolator` | `"bspline"` |  |
| `--finer-interpolator` | `"bspline"` |  |
| `--finest-stage`, `--no-finest-stage` | `false` |  |
| `--finest-k` | `8` |  |
| `--refine-head` | `"none"` |  |
| `--refine-ch` | `16` |  |
| `--refine-rounds` | `1` |  |
| `--refine-share`, `--no-refine-share` | `true` |  |
| `--rbf-k` | `16` |  |
| `--rbf-sigma` | `6.0` |  |
| `--svf-steps` | `7` |  |
| `--max-node-magnitude` | `0.0` |  |
| `--sim-loss` | `"lncc"` |  |
| `--sim-alpha` | `0.5` |  |
| `--lncc-window` | `9` |  |
| `--lncc-windows` | `""` |  |
| `--lam-sim` | `1.0` |  |
| `--lam-aux-sim` | `0.25` |  |
| `--aux-sim-scale` | `2` |  |
| `--lam-diff` | `0.01` |  |
| `--lam-bend` | `0.01` |  |
| `--stage-reg-weights` | `"1,1,1"` |  |
| `--physical-regularization`, `--no-physical-regularization` | `false` |  |
| `--lam-jac` | `0.02` |  |
| `--lam-cell-jac` | `0.0` |  |
| `--jac-margin` | `0.0` |  |
| `--jac-loss` | `"all"` |  |
| `--lam-cap` | `0.005` |  |
| `--lam-dice` | `2.0` |  |
| `--dice-loss` | `"hybrid"` |  |
| `--dice-w-coarse` | `0.6` |  |
| `--dice-w-fine` | `1.0` |  |
| `--dice-w-finer` | `1.0` |  |
| `--dice-w-finest` | `1.0` |  |
| `--dice-w-refine` | `1.0` |  |
| `--dice-chunk` | `2` |  |
| `--mask-similarity`, `--no-mask-similarity` | `true` |  |
| `--checkpoint`, `--no-checkpoint` | `true` |  |
| `--lam-inverse` | `0.0` |  |
| `--lam-sym` | `0.0` |  |
| `--inverse-mode` | `"displacement"` |  |
| `--inverse-border` | `2` |  |
| `--profile-macs`, `--no-profile-macs` | `true` |  |
| `--train-pairs-json` | `null` |  |
| `--val-pairs-json` | `null` |  |
| `--train-pair-source` | `"registration_train"` | ['adjacent', 'registration_train'] |
| `--train-ratio` | `1.0` |  |
| `--train-limit` | `null` |  |
| `--val-limit` | `null` |  |
| `--prealign` | `"none"` | ['rigid', 'none', 'deeds_affine', 'deeds_affine_zsearch']; ANTs rigid, none (one grid), deeds linearBCV affine, or the same with a head-to-foot start search (deeds_affine.py) |
| `--normalization` | `"robust"` | ['none', 'minmax', 'robust', 'zscore'] |
| `--seed` | `42` |  |
| `--epochs` | `200` |  |
| `--batch-size` | `1` |  |
| `--lr` | `0.0003` |  |
| `--weight-decay` | `1e-05` |  |
| `--grad-clip` | `1.0` |  |
| `--val-every` | `1` |  |
| `--save-every` | `10` |  |
| `--patience` | `10` |  |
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
| `--dice-weight` | `"==SUPPRESS=="` | Alias for --lam-dice; zero disables training segmentation supervision |
| `--no-dice-loss` | `"==SUPPRESS=="` |  |
| `--label-ids-json` | `null` |  |
| `--cell-metrics`, `--no-cell-metrics` | `false` |  |
| `--train-metrics`, `--no-train-metrics` | `false` |  |
| `--augment`, `--no-augment` | `false` | Training augmentation on the GPU: the same random flips and small affine for both images, masks and labels; independent gamma and bias field per image (default: False) |
| `--augment-strength` | `1.0` | Scales every augmentation range (1 = up to 5 degrees, scale within 0.95-1.05, gamma exp(+-0.3), bias field sd 0.1) |
| `--resume` | `"auto"` |  |
| `--no-resume` | `null` |  |
| `--output-dir` | `null` |  |
| `--models` | `"all"` | all, fine, coarsetofine, coarsetofinest, or comma-separated model names |
| `--experiments` | `"core"` | core (E01-E09), extension (E10-E12), matching (E13-E16), combined (E17-E20), ablation (E21-E23), all, or comma-separated IDs; join presets with + to combine them (e.g. E04+E13) |
| `--jac-weight` | `0.02` | Dataset base Jacobian weight; experiments that set lam_jac are scaled by jac-weight/0.02 |
| `--seeds` | `"42"` |  |
| `--phase` | `"all"` | ['train', 'test', 'all'] |
| `--project-dir` | `"/path/to/VoteMorph/research/VoteMorph"` |  |
| `--output-root` | `"experiments/ablation_v2"` |  |
| `--test-pairs-json` | `null` | Test pair files; with several, each gets its own testing_<split>_<file stem> folder |
| `--eval-split` | `"test"` | ['val', 'test'] |
| `--test-images-dir` | `"imagesTs"` |  |
| `--test-masks-dir` | `"masksTs"` |  |
| `--test-labels-dir` | `"labelsTs"` |  |
| `--without-labels` | `false` |  |
| `--dry-run` | `false` |  |
| `--smoke` | `false` |  |
| `--inverse-weight` | `0.01` |  |
| `--symmetric` | `false` | Test the SVF models with symmetric inference (forward field averaged with the inverted reverse prediction); results go to testing folders ending in _symmetric. Displacement models are tested the standard way |
| `--model-lam-diff` | `[]` | Diffusion weight for one model, overriding --lam-diff for it; repeatable, the last value per model wins |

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
