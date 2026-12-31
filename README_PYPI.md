<p align="center">
  <img src="https://huggingface.co/VoteMorph/VoteMorph/resolve/main/assets/votemorph-logo.png" alt="VoteMorph logo" height="140">
</p>

# VoteMorph: Learning Sparse Bipartite Graph Correspondences for Diffeomorphic Medical Image Registration

Mostafa Salem, Salma Hassan, Vijay Ram Kumar Papineni, Ayman Elsayed, and Mohammad Yaqub

[Code on GitHub](https://github.com/BioMedIA-MBZUAI/VoteMorph) · [Weights on Hugging Face](https://huggingface.co/VoteMorph/VoteMorph)

![Overview of VoteMorph](https://huggingface.co/VoteMorph/VoteMorph/resolve/main/assets/overview.png)

VoteMorph registers two 3D volumes in one pass. It places nodes on a regular lattice in the fixed and the moving image and lets each fixed node attend to its nearest moving nodes with bipartite graph attention. Every attention head casts a vote for the displacement of the node, and the votes are decoded into a smooth, diffeomorphic deformation over three coarse-to-fine levels, followed by a small dense residual head. The model has 4.95 million parameters.

## Highlights

- **Accurate with few parameters.** Highest Dice on OASIS, LPBA40 and Mindboggle-101 and on the large organs of Learn2Reg Abdomen CT-CT against 28 baselines, with a third of the parameters of the strongest baseline.
- **Smooth fields.** Stationary velocity fields; fewer than 0.06% folded voxels on every dataset.
- **Whole volumes.** No patches and no stitching; 0.91 s per registration on one GPU (network forward pass on the OASIS grid, NVIDIA RTX A6000).
- **Easy to use.** One command or three lines of Python; four pretrained models; one command to fine-tune or train on your own images.

## Installation

```bash
pip install votemorph
# optional extras: HTML report figures and affine pre-alignment
pip install "votemorph[all]"
```

Requirements: Python 3.10 or newer and PyTorch 2.1 or newer. A GPU with about 12 GB of memory is recommended; the CPU works but is slow.

## Quick start

Command line:

```bash
votemorph register --fixed fixed.nii.gz --moving moving.nii.gz --model brain-oasis --out result/ --report
```

Python:

```python
import votemorph

result = votemorph.register("fixed.nii.gz", "moving.nii.gz", model="brain-oasis")
print(result.summary())          # time, folded voxels, SD of log-Jacobian
result.save("result/", report=True, fixed="fixed.nii.gz", moving="moving.nii.gz")
```

The pretrained weights are downloaded on first use to `~/.cache/votemorph` (change it with `VOTEMORPH_HOME`).

### Output files

| File | Content |
| --- | --- |
| `warped.nii.gz` | Moving image resampled onto the fixed image |
| `displacement.nii.gz` | Displacement field in millimetres (world coordinates, 5D vector NIfTI) |
| `jacobian.nii.gz` | Jacobian determinant of the deformation |
| `warped_labels.nii.gz` | Warped label map (with `--moving-labels`) |
| `summary.json` | Run time, folded voxels, SD of log-Jacobian, and Dice if both label maps are given |
| `report.html` | Visual report: images, difference, deformation grid, Jacobian (with `--report`) |

Apply a computed deformation to another image or label map of the moving subject:

```bash
votemorph warp --image moving_labels.nii.gz --displacement result/displacement.nii.gz --labels --out warped_labels.nii.gz
```

## Fine-tune or train on your own data

No labels are needed. Put your images, all on one voxel grid, in `my_dataset/imagesTr/` and run:

```bash
# fine-tune a pretrained model
votemorph train --data my_dataset --out runs/my_model --init brain-oasis --epochs 50

# or train from scratch with the architecture and loss of the paper
votemorph train --data my_dataset --out runs/my_model --strides 8,4,2 --lam-diff 30

# use the result like a pretrained model
votemorph register --model runs/my_model/best.pt --fixed a.nii.gz --moving b.nii.gz --out result/
```

The same in Python: `votemorph.finetune("my_dataset", "runs/my_model", init="brain-oasis")` and `votemorph.train(...)`. Ready-to-run scripts are in [`examples/`](https://github.com/BioMedIA-MBZUAI/VoteMorph/tree/main/examples), and the options are explained in [docs/training.md](https://github.com/BioMedIA-MBZUAI/VoteMorph/blob/main/docs/training.md).

## Pretrained models

| Model | Task | Trained on | Grid | Test Dice (%) |
| --- | --- | --- | --- | --- |
| `brain-oasis` | Inter-subject brain T1w MRI | OASIS (Learn2Reg release) | 160×224×192, 1 mm | 82.78 |
| `brain-lpba40` | Inter-subject brain T1w MRI | LPBA40 | 160×192×160, 1 mm | 72.64 |
| `brain-mindboggle` | Inter-subject brain T1w MRI | Mindboggle-101 | 160×192×160, 1 mm | 68.36 |
| `abdomen-ct` | Inter-subject abdominal CT | Learn2Reg Abdomen CT-CT | 192×160×256, 2 mm | 53.00 (13 organs), 81.30 (4 large organs) |

Dice values are the means over three training seeds reported in the paper; the released weights are the seed-42 models. `votemorph models` lists the models and what each one expects as input.

**What the models expect.** Every model was trained on one dataset, with that dataset's preprocessing. The two images must be on the same voxel grid, and the brain models expect skull-stripped images that are already affinely aligned. `votemorph prepare` (or `--prepare`) resamples a pair to the grid of a model, and `--align` adds an affine alignment with ANTs. Skull stripping is not included. Images from other scanners, protocols or body regions are outside what was evaluated; check the report before using a result.

## Results

Test-set results from the paper (mean over test pairs; all learned methods are averaged over three training seeds and tested with the best-validation checkpoint).

| Method | Params (M) | OASIS DSC | LPBA40 DSC | Mindboggle-101 DSC | Abdomen CT DSC₄ | Abdomen CT DSC₁₃ |
| --- | --- | --- | --- | --- | --- | --- |
| SyN | – | 77.72 | 70.06 | 60.25 | 67.77 | 44.72 |
| deedsBCV | – | 76.47 | 70.27 | 57.26 | 72.03 | 47.86 |
| VoxelMorph-2 | 0.30 | 74.90 | 61.79 | 60.12 | 53.45 | 32.38 |
| GroupMorph | 20.4 | 81.53 | 71.25 | 67.35 | 73.72 | 47.23 |
| ModeTv2-Large | 14.4 | 82.27 | 72.46 | 68.31 | 78.91 | 52.49 |
| ModeTv2-diff-Large | 14.4 | 82.15 | 72.53 | 68.14 | 78.99 | 52.78 |
| **VoteMorph** | **4.95** | **82.78** | **72.64** | **68.36** | **81.30** | **53.00** |

All 28 baselines, with HD95 and folding, are in [`results/`](https://github.com/BioMedIA-MBZUAI/VoteMorph/tree/main/results) as one CSV file per dataset. On the 13 abdominal organs the difference to the two large ModeTv2 models is not statistically significant.

## Reproducing the paper

The code used for the paper is in [`research/`](https://github.com/BioMedIA-MBZUAI/VoteMorph/tree/main/research):

- `research/VoteMorph`: training, inference and evaluation of VoteMorph and its ablations.
- `research/Baseline_Comparison`: the 28 baselines under one training and evaluation protocol.
- `research/task_recipes`: one recipe per dataset with the settings of the paper.

See [docs/reproduce.md](https://github.com/BioMedIA-MBZUAI/VoteMorph/blob/main/docs/reproduce.md) for data preparation and the exact commands.

## Documentation

Full documentation is in [`docs/`](https://github.com/BioMedIA-MBZUAI/VoteMorph/tree/main/docs) (installation, usage, models, training and fine-tuning, Python API, outputs, reproducing the paper). Build it locally with `pip install "votemorph[docs]"` and `mkdocs serve`.

## Citation

If you use VoteMorph, please cite:

```bibtex
@article{salem2026votemorph,
  title   = {VoteMorph: Learning Sparse Bipartite Graph Correspondences for Diffeomorphic Medical Image Registration},
  author  = {Salem, Mostafa and Hassan, Salma and Papineni, Vijay Ram Kumar and Elsayed, Ayman and Yaqub, Mohammad},
  journal = {arXiv preprint},
  year    = {2026},
  note    = {arXiv identifier to be added}
}
```

## License and third-party code

VoteMorph is released under the [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0) (see the `LICENSE` file). The license covers the code written for this project (`src/`, `tools/`, `tests/`, `examples/`, `docs/` and `research/VoteMorph`) and the pretrained weights. Research, teaching, personal study and use by academic, non-profit, public health and government institutions are permitted. Commercial use requires a separate written license from the copyright holder.

Redistributions must keep the `Required Notice:` lines at the top of `LICENSE`. If VoteMorph contributes to a publication, presentation or other output, please cite the paper (see [Citation](#citation) and `CITATION.cff`).

The baseline implementations in `research/Baseline_Comparison` are adapted from their authors' public code and keep their original licenses; see [THIRD_PARTY.md](https://github.com/BioMedIA-MBZUAI/VoteMorph/blob/main/THIRD_PARTY.md).
