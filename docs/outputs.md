# Outputs and report

`votemorph register --out result/` writes:

| File | Content |
| --- | --- |
| `warped.nii.gz` | Moving image resampled onto the fixed image (linear interpolation, original intensities). |
| `displacement.nii.gz` | Displacement in millimetres in world (RAS) coordinates, stored as a 5D vector NIfTI on the fixed grid. |
| `jacobian.nii.gz` | Jacobian determinant. Values below 1 are local shrinkage, above 1 expansion; values at or below 0 are folded voxels. |
| `warped_labels.nii.gz` | Warped moving label map, with `--moving-labels`. |
| `summary.json` | `seconds`, `folding_percent`, `sd_log_jacobian`, mean displacement, and Dice when both label maps are given. |
| `report.html` | With `--report`. |
| `prepared/` | With `--prepare`: the resampled fixed and moving images. |

## Direction of the field

The field is defined on the fixed grid. A fixed voxel at position `x` takes its value from the moving image at `x + u(x)`. This is the convention for resampling the moving image (a "pull" field).

## The report

`report.html` is a single file with the fixed, moving and warped images in three planes, the absolute difference after registration, the deformation grid and the Jacobian determinant with folded voxels outlined.

![Report example](img/qualitative_brain.png)

## Quality checks

- `folding_percent` should be far below 1%. The models of the paper fold in fewer than 0.06% of the voxels on average.
- A large remaining difference along the outline of the brain usually means the images were not skull-stripped or aligned in the same way.
