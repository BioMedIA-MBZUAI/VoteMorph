# Model variants and efficiency measurements

## Index

- [Selectable variants](#selectable-variants)
- [Training and testing a variant](#training-and-testing-a-variant)
- [Separate output folders and resume](#separate-output-folders-and-resume)
- [Automatic efficiency reports](#automatic-efficiency-reports)
- [Profile an existing checkpoint](#profile-an-existing-checkpoint)
- [Collect comparison results](#collect-comparison-results)
- [Measurement definitions](#measurement-definitions)
- [Smoke checks and verification](#smoke-checks-and-verification)

## Selectable variants

Every dense VoxelMorph class, every named TransMorph configuration, and the UTSRMorph and ModeTv2 configurations are exposed (TransMatch and GMF have one configuration each). These selectors use the supplied constructors/configuration values; they do not replace the architectures.

| Project | Selector | Source |
| --- | --- | --- |
| VoxelMorph | `VxmDense_1` | `models.py`: encoder 16,32,32,32; decoder 32,32,32,32,8,8 (VoxelMorph-1, CVPR 2018) |
| VoxelMorph | `VxmDense_2` | `models.py`: encoder 16,32,32,32; decoder 32,32,32,32,32,16,16 |
| VoxelMorph | `VxmDensex2` | `models.py`: encoder 32,64,64,64; decoder 64,64,64,64,64,32,32 |
| VoxelMorph | `VxmDense_huge` | `models.py`: encoder 14,28,144,320; decoder 1152,1152,320,144,28,14,14 |
| VoxelMorph-diff | `VoxelMorph-diff` | Supplied probabilistic `VoxelMorphMICCAI2019` model, separate project |
| TransMorph | `TransMorph` | Standard configuration, embedding dimension 96 |
| TransMorph | `TransMorph-Tiny` | Embedding dimension 6 |
| TransMorph | `TransMorph-Small` | Embedding dimension 48 |
| TransMorph | `TransMorph-Large` | Embedding dimension 128; depths 2,2,12,2 |
| TransMorph | `TransMorph-No-Conv-Skip` | Convolution skip connections disabled |
| TransMorph | `TransMorph-No-Trans-Skip` | Transformer skip connections disabled |
| TransMorph | `TransMorph-No-Skip` | Both skip types disabled |
| TransMorph | `TransMorph-Lrn` | Learnable absolute positional embedding enabled |
| TransMorph | `TransMorph-Sin` | Sinusoidal positional embedding enabled |
| TransMorph | `TransMorph-No-RelPosEmbed` | Relative positional embedding disabled |
| TransMorph | `TransMorph_diff` | Supplied probabilistic diffeomorphic model |
| TransMorph | `TransMorph_bspl` | Supplied B-spline model |
| TransMorph | `TransMorph_Bayes` | Supplied dropout Bayesian model; averages 8 predictions by default |
| UTSRMorph | `UTSRMorph` | Official configuration: embed 96, depths 2,2,4,2, heads 4,4,8,8 |
| UTSRMorph | `UTSRMorph-Small` | Embed 48, depths 2,2,2,2, heads 4,4,4,4 |
| UTSRMorph | `UTSRMorph-Large` | Embed 128, depths 2,2,18,2, heads 4,4,8,16 (paper Table I) |
| OTMorph | `OTMorph` | Transport UNet + diffeomorphic registration U-Net + transport critic (official networks) |
| GroupMorph | `GroupMorph` | Official network, groups 4,2,2, 8 basic channels |
| ModeTv2 | `ModeTv2` | Small: 8 first-layer channels, head dim 6, heads 8,4,2,1,1 |
| ModeTv2 | `ModeTv2-Large` | 32 first-layer channels, head dim 12, heads 32,16,8,4,1 |
| ModeTv2 | `ModeTv2-diff` | Small, with scaling and squaring at each level |
| ModeTv2 | `ModeTv2-diff-Large` | Large, with scaling and squaring at each level |
| TransMatch | `TransMatch` | Official network: dual-stream Swin encoder (embed 96, depths 2,2,4,2, heads 4,4,8,8) with cross-attention at four levels |
| GMF | `GMF` | Implemented from the paper (no official code): five-level encoder with TMAF, coarse-to-fine decoder with GDLAM; widths 8–128 |

`VoxelMorph` remains an alias for `VxmDense_2`, preserving the existing command and default output folder. Do not include both names in one campaign: they select the same architecture. The 40 accepted campaign names represent 39 distinct models/methods: 35 learned variants and 4 conventional methods. The launcher's default selection remains the original 12 learned models plus 4 conventional methods; the task recipes add UTSRMorph, OTMorph, GroupMorph, ModeTv2, TransMatch and GMF. `--all-variants` expands the campaign to all 39 distinct entries.

## Training and testing a variant

From the `Baseline_Comparison/` folder, this trains/resumes and then evaluates each selected variant on `best.pt` (`testing/`):

```bash
bash run_baselines.sh \
    --models VxmDense_1 VxmDense_2 VxmDensex2 VxmDense_huge \
             TransMorph TransMorph-Tiny TransMorph-Small TransMorph-Large \
             TransMorph_diff TransMorph_bspl TransMorph_Bayes \
             UTSRMorph UTSRMorph-Small UTSRMorph-Large \
             ModeTv2 ModeTv2-Large ModeTv2-diff ModeTv2-diff-Large TransMatch GMF \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --test-pairs-json /path/to/registration_test.json \
    --device cuda --prealign none --patience 10 \
    --output-root experiments/baselines
```

Use `--phase train`, `--phase test`, or `--phase smoke` to run only that phase. `--dry-run` prints the commands. To include the positional-embedding and skip-connection variants too, list their exact selectors above, or use `--all-variants` for every supplied model/method. These commands execute serially.

Direct VoxelMorph example:

```bash
python VoxelMorph/train_vxm.py \
    --variant VxmDensex2 \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --output-root experiments/baselines --device cuda

python VoxelMorph/infer.py \
    --variant VxmDensex2 \
    --checkpoint experiments/baselines/VxmDensex2/training/best.pt \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --output-root experiments/baselines --device cuda
```

Direct TransMorph example:

```bash
python TransMorph/train_TransMorph.py \
    --variant TransMorph-Tiny \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json \
    --output-root experiments/baselines --device cuda

python TransMorph/infer_TransMorph.py \
    --checkpoint experiments/baselines/TransMorph-Tiny/training/best.pt \
    --root-dir /path/to/dataset \
    --test-pairs-json /path/to/registration_test.json \
    --output-root experiments/baselines --device cuda
```

The generic `infer.py`/`infer_TransMorph.py` restores the exact architecture from its checkpoint when `--variant` is omitted. If supplied, `--variant` checks that the checkpoint matches. Diff, B-spline and Bayes have their own entry points. Every newly added dense/configuration selector has dedicated `train_<selector>.py` and `infer_<selector>.py` entries. All selectors have `run_train_<selector>.sh`, `run_test_<selector>.sh`, and `run_smoke_test_<selector>.sh` in their project; existing entry-point names remain available.

Examples of dedicated shell entry points:

```bash
bash TransMorph/run_train_TransMorph-Tiny.sh --root-dir /path/to/dataset
bash TransMorph/run_test_TransMorph-Tiny.sh --root-dir /path/to/dataset
bash VoxelMorph/run_train_VxmDensex2.sh --root-dir /path/to/dataset
bash VoxelMorph/run_test_VxmDensex2.sh --root-dir /path/to/dataset
```

Shell defaults are relative to the project directory. Direct Python defaults are relative to the current working directory. Pass explicit manifests when the fallback dataset.json does not contain the required pair lists. The shared dataset, label metrics, losses, patience 5 and optional rigid settings are otherwise unchanged.

## Separate output folders and resume

With `--output-root experiments/baselines`, each selected architecture writes:

```text
experiments/baselines/VxmDensex2/training/best.pt
experiments/baselines/VxmDensex2/training/last.pt
experiments/baselines/VxmDensex2/training/config.json
experiments/baselines/VxmDensex2/training/history.csv
experiments/baselines/VxmDensex2/training/efficiency.json
experiments/baselines/VxmDensex2/training/efficiency_epochs.csv
experiments/baselines/VxmDensex2/testing/run_XXXXXXXX/
experiments/baselines/TransMorph-Tiny/training/
experiments/baselines/TransMorph-Tiny/testing/run_XXXXXXXX/
```

`--output-dir` remains an explicit override for one phase. Automatic directory naming uses the selected variant; inference uses the checkpoint's saved run name. A test run creates a new `run_*` subdirectory every time.

`python VoxelMorph/train_vxm.py` with no `--variant` retains `experiments/VoxelMorph/training`; explicitly selecting `--variant VxmDense_2` uses `experiments/VxmDense_2/training`. The existing `VoxelMorph` campaign entry also retains its old folder. Existing runs are never renamed. Continue them with the same selector/output directory and `--resume auto`.

Saved configuration records both `model` (family) and `variant` (exact architecture). A conflicting variant on resume/inference raises an error. Model parameters and optimizer state are not silently transferred between variants. For an existing generic TransMorph variant run, repeat `--variant` when resuming training; generic inference can identify it from the checkpoint alone.

## Automatic efficiency reports

All 24 learned variants now record profiling information automatically. CPU runs use null values for CUDA memory.

| Report | Measurements |
| --- | --- |
| `training/efficiency.json` | Parameter counts/bytes, device/software, native/padded grid, supported training-step GMACs, supported eval-forward GMACs once validation runs, per-epoch memory records and peak summaries |
| `training/efficiency_epochs.csv` | Epoch, batch size, GPU, training-stage duration, peak allocated/reserved training memory and validation memory |
| `testing/run_*/efficiency.json` | Parameter counts, per-prediction GMAC estimate, warm-up policy, shape/device, inference mean/median/std/min/max time and peak GPU memory |
| `testing/run_*/efficiency_pairs.csv` | Per-pair inference time and peak allocated/reserved memory |
| `testing/run_*/<variant>.csv` | Existing registration metrics plus `inference_seconds`, `inference_gmacs`, `parameters_total`, and `peak_cuda_reserved_gib` |

The console displays the parameter count, GMACs when measured, inference timing and memory summaries. Resume preserves previously measured epoch rows; epochs completed before this update have no retroactive training-memory measurement. Completed training is not restarted just to generate profiling data. Use the standalone profiler to measure an existing checkpoint's forward compute/memory/time.

| Option | Default | Effect |
| --- | --- | --- |
| `--profile-macs` / `--no-profile-macs` | Enabled | Count supported operators on the first training step and first validation prediction; testing uses an untimed pass. Disabling leaves GMACs null and keeps memory/timing reports. |
| `--warmup-steps` | 2 | Untimed forward passes before the first timed test pair. Training does not warm up separately. With counting enabled, at least one untimed pass is required even when this is 0. |
| `--output-root` | `experiments` | Direct learned commands: parent of variant directories. Campaign default remains `experiments/baselines`. |
| `--variant` | Entry-point default for training; checkpoint for generic inference | Exact architecture. |
| `--output-dir` | Not supplied | Optional explicit phase directory; overrides automatic folder construction. |

The campaign forwards `--profile-macs` and `--warmup-steps` to learned runs. Conventional methods keep their per-pair registration timing. Neural GMACs and parameter counts do not apply to NiftyReg, SyN or deedsBCV, or to iterative LDDMM optimization in the same sense as a single learned-model prediction. This update does not add external-process GPU-memory tracking for conventional binaries.

## Profile an existing checkpoint

The standalone profiler does not train or alter the checkpoint. Run it from the corresponding project or use the project prefix as below. It generates synthetic inputs at the checkpoint's saved full volume size, performs 5 untimed warm-up passes, and times 20 predictions with batch size 1:

```bash
python VoxelMorph/profile_baseline.py \
    --checkpoint experiments/baselines/VxmDensex2/training/best.pt \
    --device cuda --warmup-steps 5 --repeats 20

python TransMorph/profile_baseline.py \
    --checkpoint experiments/baselines/TransMorph-Tiny/training/best.pt \
    --device cuda --warmup-steps 5 --repeats 20
```

Default output: the training directory's parent, then `profiling/run_*/efficiency.json` and `benchmark.csv`. `--output-dir` overrides that parent. Additional defaults: `--threads 4`, `--profile-macs` enabled. The script has no variant override because the checkpoint is authoritative. It measures inference only; actual training memory is captured during training with the real optimizer, loss and batch size.

## Collect comparison results

From the combined archive root:

```bash
python collect_efficiency.py \
    --output-root experiments/baselines \
    --csv experiments/baselines/model_efficiency.csv
```

The collector is also included in every learned project and needs only Python's standard library. It produces one row per report and preserves separate training, actual testing and synthetic benchmark measurements. The `report` column links each row to its source path. It does not average incompatible shapes/devices or silently merge repeated tests. Default `--csv`: `<output-root>/model_efficiency.csv`.

## Measurement definitions

**GMACs.** Counts use PyTorch `FlopCounterMode` on executed operators. Convolution and matrix-product formulas—including supported attention products—use two FLOPs per multiply-accumulate. Reported GMACs are the selected operator FLOPs divided by `2 × 10^9`. This is a supported-operator estimate, not an exhaustive hardware instruction count. Interpolation, most elementwise functions, softmax and unregistered custom kernels are not included. The report lists counted operator FLOPs and uncounted operator calls so coverage is visible. See the [PyTorch counter documentation](https://docs.pytorch.org/docs/main/generated/torch.utils.flop_counter.FlopCounterMode.html).

The forward count is for one moving/fixed volume pair at the saved padded size. Bayes includes all configured Monte Carlo samples, not just one sample. CycleMorph parameter totals include both stored networks; test GMACs/time cover its moving-to-fixed prediction branch. The separate training count covers the first training batch's forward/loss/backward supported operations, including recomputation, and excludes the optimizer. Do not compare that value directly with inference GMACs.

**GPU memory.** Values are in GiB (`bytes / 1024^3`). Peak allocated memory measures tensor allocations managed by PyTorch; peak reserved memory also includes its allocator cache. Peaks are reset per training/validation phase and per timed prediction. Resetting peaks does not clear reserved caches; validation reserved memory can retain training's cache. CUDA contexts, external-library allocations and other processes are outside these counters. These are not total `nvidia-smi` device usage. See [allocated-memory](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.max_memory_allocated.html) and [reserved-memory](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.max_memory_reserved.html) definitions.

**Time.** Learned inference uses synchronized wall-clock prediction time, including the model's deformation integration/image warp. It excludes data loading, optional rigid registration, CPU-to-GPU transfer, evaluation metrics and saving. Untimed warm-up/counting passes are excluded; RNG state is restored after those passes. The training-stage duration includes its data loading, transfers, forward/backward/optimizer, loss checks and progress reporting, but excludes validation. First-step operator instrumentation can add CPU overhead to that training-stage duration. The reported inference times are measured without the operator counter active.

Use the same GPU, PyTorch build, precision, shape, batch size, CPU thread count and Bayes sample count for comparisons. Run timing benchmarks with the GPU otherwise idle; concurrent experiments affect latency. Actual dataset timings and repeated synthetic-input benchmark timings are kept distinct.

## Smoke checks and verification

A full smoke test uses 3 training pairs, 2 validation pairs, 1 epoch and inference on 2 validation pairs:

```bash
bash VoxelMorph/run_smoke_test_VxmDensex2.sh \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json --device cuda

bash TransMorph/run_smoke_test_TransMorph-Tiny.sh \
    --root-dir /path/to/dataset \
    --train-pairs-json /path/to/registration_train.json \
    --val-pairs-json /path/to/registration_val.json --device cuda
```

Profiling checks and data-free model checks:

```bash
python VoxelMorph/verify_profiling.py --device cuda
python VoxelMorph/verify_baseline.py --model VxmDensex2 --device cuda
python TransMorph/verify_baseline.py --model TransMorph-Tiny --device cuda
```

`verify_profiling.py` checks analytical Conv3d, linear and attention counts, RNG restoration, the disabled counter and CPU/CUDA memory reporting. `verify_baseline.py` checks forward/backward, Dice gradients, displacement direction and checkpoint reload.
