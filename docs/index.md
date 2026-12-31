---
hide:
  - navigation
  - toc
title: VoteMorph
---

<div class="vm-hero" markdown>

<img class="vm-logo" src="assets/votemorph-logo-animated.svg" alt="VoteMorph logo: the moving image (orange) is registered onto the fixed image (blue) by the votes of lattice nodes">

<h1>VoteMorph: Learning Sparse Bipartite Graph Correspondences for Diffeomorphic Medical Image Registration</h1>

<p class="vm-authors"><b>Mostafa Salem</b><sup>1,2</sup>, Salma Hassan<sup>1</sup>, Vijay Ram Kumar Papineni<sup>3</sup>, Ayman Elsayed<sup>3</sup>, Mohammad Yaqub<sup>1</sup></p>

<p class="vm-affil"><sup>1</sup>Mohamed bin Zayed University of Artificial Intelligence (MBZUAI), Abu Dhabi, UAE<br>
<sup>2</sup>Department of Computer Science, Faculty of Computers and Information, Assiut University, Assiut, Egypt<br>
<sup>3</sup>Sheikh Shakhbout Medical City, Abu Dhabi, UAE</p>

<p class="vm-buttons">
<a class="md-button vm-soon" aria-disabled="true">Paper (arXiv, coming soon)</a>
<a class="md-button md-button--primary" href="https://github.com/BioMedIA-MBZUAI/VoteMorph">Code</a>
<a class="md-button" href="https://huggingface.co/VoteMorph/VoteMorph">Pretrained models</a>
<a class="md-button" href="https://pypi.org/project/votemorph/">PyPI</a>
<a class="md-button" href="quickstart/">Documentation</a>
</p>

</div>

<figure class="vm-fig" markdown>
  ![Overview of VoteMorph](img/overview.png)
  <figcaption>Node lattices in the fixed and the moving image are matched by bipartite graph attention. The votes of the attention heads are decoded into B-spline velocity fields over three levels, and a dense residual head adds voxel-level detail.</figcaption>
</figure>

<div class="vm-stats">
  <div class="vm-stat"><b>82.78%</b><span>Dice on OASIS, the highest of 29 methods</span></div>
  <div class="vm-stat"><b>4.95 M</b><span>parameters, a third of the strongest baseline</span></div>
  <div class="vm-stat"><b>&lt; 0.06%</b><span>folded voxels on every dataset</span></div>
  <div class="vm-stat"><b>0.91 s</b><span>per registration of a whole volume on one GPU</span></div>
</div>

## Abstract

Most learning-based methods for deformable image registration regress a dense deformation field from convolutional or Transformer features, which leaves the underlying correspondences implicit. We present VoteMorph, a framework that formulates deformable registration as sparse correspondence learning on a bipartite graph. Each node of a regular lattice over the fixed image attends to its nearest nodes in the moving image through multi-head graph attention with a learned position bias. Each head yields a soft correspondence, summarized by a vote (the attention-weighted mean offset to the candidates) and a confidence (the peak attention weight), and a node head decodes the votes into the coefficients of a B-spline stationary velocity field. Three levels with decreasing node stride, followed by a small dense residual head, refine the alignment, and training uses a symmetric similarity based on the closed-form inverse of the transformation. VoteMorph is trained without labels and compared under a common protocol with 24 learning-based and 4 optimization-based methods on inter-subject registration. With 4.95 M parameters, it significantly outperforms every baseline on three brain MRI datasets, reaching a Dice similarity coefficient (DSC) of 82.78% on OASIS, 72.64% on LPBA40, and 68.36% on Mindboggle101. On abdominal CT, it significantly improves the DSC of the four large organs by 2.3 points over the best baseline and shows no statistically significant difference from that baseline over all 13 organs. Fewer than 0.06% of the voxels fold on every dataset, and the attention of each node can be inspected directly.

## How it works

<figure class="vm-fig" markdown>
  ![Matching between the two node lattices](img/matching.png)
  <figcaption>Each fixed node attends to its nearest moving nodes. Every attention head casts a vote for the displacement of the node, together with a confidence.</figcaption>
</figure>

1. **Two lattices.** Nodes are placed on a regular lattice in the fixed and in the moving image, and each node carries a feature vector from a shared encoder.
2. **Votes.** Each fixed node attends to its nearest moving nodes with multi-head bipartite graph attention. Each head gives a vote (the attention-weighted mean offset) and a confidence (the peak attention weight).
3. **Smooth deformation.** A node head decodes the votes into the coefficients of a B-spline stationary velocity field, which is integrated into a diffeomorphic deformation.
4. **Coarse to fine.** Three levels with decreasing node stride refine the alignment, and a small dense residual head adds voxel-level detail.

## Results

Test-set results from the paper: mean over the test pairs, with all learned methods averaged over three training seeds and tested with the best-validation checkpoint. DSC in %.

| Method | Params (M) | OASIS | LPBA40 | Mindboggle-101 | Abdomen CT, 4 large organs | Abdomen CT, 13 organs |
| --- | --- | --- | --- | --- | --- | --- |
| SyN | – | 77.72 | 70.06 | 60.25 | 67.77 | 44.72 |
| deedsBCV | – | 76.47 | 70.27 | 57.26 | 72.03 | 47.86 |
| VoxelMorph-2 | 0.30 | 74.90 | 61.79 | 60.12 | 53.45 | 32.38 |
| GroupMorph | 20.4 | 81.53 | 71.25 | 67.35 | 73.72 | 47.23 |
| ModeTv2-Large | 14.4 | 82.27 | 72.46 | 68.31 | 78.91 | 52.49 |
| ModeTv2-diff-Large | 14.4 | 82.15 | 72.53 | 68.14 | 78.99 | 52.78 |
| **VoteMorph** | **4.95** | **82.78** | **72.64** | **68.36** | **81.30** | **53.00** |

All 28 baselines, with HD95 and folding, are in the [`results/`](https://github.com/BioMedIA-MBZUAI/VoteMorph/tree/main/results) folder of the repository as one CSV file per dataset. On the 13 abdominal organs the difference to the two large ModeTv2 models is not statistically significant.

<figure class="vm-fig" markdown>
  ![Qualitative comparison on OASIS](img/qualitative_brain.png)
  <figcaption>Qualitative comparison on a test pair of OASIS.</figcaption>
</figure>

<figure class="vm-fig" markdown>
  ![Qualitative comparison on abdominal CT](img/qualitative_abdomen.png)
  <figcaption>Qualitative comparison on a test pair of Learn2Reg Abdomen CT-CT.</figcaption>
</figure>

## Try it

```bash
pip install votemorph
votemorph register --fixed fixed.nii.gz --moving moving.nii.gz --model brain-oasis --out result/ --report
```

```python
import votemorph

result = votemorph.register("fixed.nii.gz", "moving.nii.gz", model="brain-oasis")
print(result.summary())          # time, folded voxels, SD of log-Jacobian
result.save("result/", report=True, fixed="fixed.nii.gz", moving="moving.nii.gz")
```

Four pretrained models are downloaded on first use. Continue with:

- [Installation](installation.md) and [Quick start](quickstart.md)
- [Pretrained models](models.md): what each model was trained on and what it expects
- [Preparing your images](preparing.md): bringing your data onto the grid of a model
- [Training and fine-tuning](training.md): your own data, with or without a pretrained model
- [Reproducing the paper](reproduce.md): training and evaluating VoteMorph and the 28 baselines

## Citation

```bibtex
@article{salem2026votemorph,
  title   = {VoteMorph: Learning Sparse Bipartite Graph Correspondences for Diffeomorphic Medical Image Registration},
  author  = {Salem, Mostafa and Hassan, Salma and Papineni, Vijay Ram Kumar and Elsayed, Ayman and Yaqub, Mohammad},
  journal = {arXiv preprint},
  year    = {2026},
  note    = {arXiv identifier to be added}
}
```

!!! note "Scope"
    The pretrained models were trained and evaluated on research datasets. VoteMorph is research software and is not a medical device.
