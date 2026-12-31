# Quick start

## One command

```bash
votemorph register \
    --fixed fixed.nii.gz --moving moving.nii.gz \
    --model brain-oasis --out result/ --report
```

This writes the warped image, the displacement field, the Jacobian map, a JSON summary and an HTML report to `result/` (see [Outputs](outputs.md)).

The two images must be on the same voxel grid, and that grid must be the one the model was trained on. If they are not, add `--prepare` (see [Preparing your images](preparing.md)).

## With label maps

```bash
votemorph register --fixed fixed.nii.gz --moving moving.nii.gz --model brain-oasis --out result/ \
    --moving-labels moving_seg.nii.gz --fixed-labels fixed_seg.nii.gz
```

The moving label map is warped with nearest-neighbour interpolation. If the fixed label map is given too, the Dice of every label is written to `summary.json`.

## In Python

```python
import votemorph

model = votemorph.load_model("brain-oasis")          # loaded once, reused
result = model.register("fixed.nii.gz", "moving.nii.gz")

result.warped            # numpy array, moving image on the fixed grid
result.displacement      # [3, X, Y, Z], voxels: x takes its value from the moving image at x + u(x)
result.jacobian          # Jacobian determinant
result.folding_percent   # percentage of voxels with a non-positive Jacobian determinant
result.save("result/")
```
