# Python API

## `votemorph.register(fixed, moving, model="brain-oasis", device=None, **options)`

Registers `moving` to `fixed` and returns a `RegistrationResult`. Images are file paths or nibabel images. The model is loaded once and cached.

Options: `fixed_mask`, `moving_mask`, `moving_labels`, `fixed_labels`, `symmetric=False`, `strict=True`, `precision="auto"`.

## `votemorph.load_model(weights="brain-oasis", device=None)`

Returns a `VoteMorph` object. Use it to register many pairs without reloading:

```python
model = votemorph.load_model("brain-lpba40", device="cuda:0")
for fixed, moving in pairs:
    model.register(fixed, moving).save(f"out/{fixed.stem}_{moving.stem}")
```

Attributes: `grid_shape`, `spacing`, `config`, `parameters_millions`, and `model` (the `torch.nn.Module`).

## `RegistrationResult`

| Attribute | Content |
| --- | --- |
| `displacement` | `[3, X, Y, Z]` in voxels of the fixed grid. Voxel `x` takes its value from the moving image at `x + u(x)`. |
| `displacement_mm` | `[X, Y, Z, 3]` in world millimetres. |
| `warped` | Moving image on the fixed grid. |
| `jacobian` | Jacobian determinant. |
| `warped_labels`, `dice` | When label maps were given. |
| `folding_percent` | Percentage of voxels with a non-positive Jacobian determinant. |
| `sd_log_jacobian` | Standard deviation of the log-Jacobian inside the fixed foreground. |
| `seconds` | Time of the network prediction. |

Methods: `summary()` returns a dictionary; `save(folder, prefix="", report=False, fixed=None, moving=None)` writes the files.

## `votemorph.warp(image, displacement, labels=False, device="cpu")`

Applies a displacement (the saved `displacement.nii.gz` or a voxel array) to another image on the same grid.

## `votemorph.train(data, out, init=None, epochs=200, ...)` and `votemorph.finetune(data, out, init="brain-oasis", ...)`

Train from scratch or fine-tune on a data folder; both return the path of `best.pt`. See [Training and fine-tuning](training.md) for the options.

## `votemorph.prepare.conform(image, model, order=1, reference=None)`

Resamples an image to the grid of a model. See [Preparing your images](preparing.md).
