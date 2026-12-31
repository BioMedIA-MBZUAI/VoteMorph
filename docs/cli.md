# Command line

```
votemorph register | warp | prepare | train | models | download
```

## `votemorph register`

| Option | Meaning |
| --- | --- |
| `--fixed`, `--moving` | The two NIfTI images. The moving image is deformed onto the fixed image. |
| `--out` | Output folder. |
| `--model` | Model name (default `brain-oasis`) or the path of a weights file. |
| `--fixed-mask`, `--moving-mask` | Foreground masks. Default: non-zero voxels for the brain models; the body, including the air inside it, for CT. |
| `--moving-labels`, `--fixed-labels` | Label maps; the moving one is warped, and with both the Dice is reported. |
| `--symmetric` | Average the prediction with the inverse of the fixed-to-moving prediction. Two network passes. |
| `--prepare` | Resample both images to the model grid first. |
| `--align` | With `--prepare`: affine alignment of the moving image to the fixed image with ANTs. |
| `--report` | Write `report.html`. |
| `--no-strict` | Run although the grid differs from the training grid. Accuracy is not guaranteed. |
| `--device` | `cuda`, `cuda:1` or `cpu`. |
| `--precision` | `auto` (mixed precision on GPU), `float32`, `float16` or `bfloat16`. |

## `votemorph warp`

Applies a saved deformation to another volume on the same grid, for example a segmentation of the moving subject.

```bash
votemorph warp --image moving_seg.nii.gz --displacement result/displacement.nii.gz --labels --out warped_seg.nii.gz
```

Use `--labels` for label maps (nearest neighbour); without it the image is interpolated linearly.

## `votemorph prepare`

Resamples a fixed and a moving image to the grid of a model and writes `fixed.nii.gz` and `moving.nii.gz`. See [Preparing your images](preparing.md).

## `votemorph train`

Trains from scratch, or fine-tunes a pretrained model with `--init`. See [Training and fine-tuning](training.md).

```bash
votemorph train --data my_dataset --out runs/my_model --init brain-oasis
```

## `votemorph models` and `votemorph download`

`votemorph models` lists the pretrained models, and `votemorph download brain-oasis` (or `all`) fetches weights ahead of time.
