# FAQ

**How much GPU memory does registration need?**
About 10 to 12 GB for the brain grids with mixed precision. Use `--device cpu` if you have no GPU.

**How long does it take?**
The network forward pass takes 0.91 s per registration on the OASIS grid (160×224×192 voxels) on one NVIDIA RTX A6000, as reported in the paper. Loading and saving the images add to this.

**Are the deformations invertible?**
The models predict stationary velocity fields, and the fields fold in fewer than 0.06% of the voxels on the test sets. `--symmetric` averages the forward field with the exact inverse of the backward prediction.

**Can I use my own images?**
Yes, if they match what a model was trained on (see [Pretrained models](models.md)) and are on its grid (see [Preparing your images](preparing.md)). Results on other kinds of images were not evaluated.

**Can I train on my own data?**
Yes: `votemorph train` trains from scratch or fine-tunes a pretrained model; see [Training and fine-tuning](training.md).

**I get "differs from the training grid".**
Resample the pair with `votemorph prepare`, or add `--prepare` to the register command.
