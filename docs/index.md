# VoteMorph

VoteMorph is a deep-learning method for deformable registration of 3D medical images. It matches nodes on control-point lattices of the fixed and the moving image with bipartite graph attention and produces a smooth, diffeomorphic deformation in a single pass over the whole volume.

![Overview](img/overview.png)

This site documents the `votemorph` Python package and command-line tool:

- [Installation](installation.md)
- [Quick start](quickstart.md): register two images in one command
- [Pretrained models](models.md): what each model was trained on and what it expects
- [Preparing your images](preparing.md): bringing your data onto a model's grid
- [Training and fine-tuning](training.md): your own data, with or without a pretrained model
- [Outputs and report](outputs.md)
- [Reproducing the paper](reproduce.md): training and evaluating VoteMorph and the 28 baselines

!!! note "Scope"
    The pretrained models were trained and evaluated on research datasets. VoteMorph is research software and is not a medical device.
