# Preparing your images

A model can register two images only if they are on the same voxel grid, and it was trained on one grid (see [Pretrained models](models.md)). By default `votemorph register` stops with an explanation when the grid differs.

## Resample to the model grid

```bash
votemorph prepare --fixed fixed.nii.gz --moving moving.nii.gz --model brain-oasis --out prepared/
votemorph register --fixed prepared/fixed.nii.gz --moving prepared/moving.nii.gz --model brain-oasis --out result/
```

or in one step with `votemorph register ... --prepare`.

`prepare` reorients both images to RAS, resamples the fixed image to the voxel size of the model, crops or zero-pads it around its centre to the grid shape, and samples the moving image on exactly that grid. It does **not** register anything.

## Affine alignment

VoteMorph estimates the deformable part. The brain models were trained on images that were already rigidly or affinely aligned. If your two images are not, add `--align`: the moving image is first affinely registered to the fixed image with ANTs (`pip install "votemorph[prepare]"`).

## Skull stripping

The brain models expect skull-stripped images with a zero background. Skull stripping is not part of this package; use a tool such as SynthStrip or HD-BET first.

## Masks

The foreground mask defaults to the non-zero voxels (brain models) or to the body (CT). Pass `--fixed-mask` and `--moving-mask` to use your own.

## Other grids

`--no-strict` runs a model on a grid that differs from its training grid. The network accepts it, but the result was not evaluated; check it carefully.
