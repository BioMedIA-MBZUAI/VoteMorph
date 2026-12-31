"""Register two volumes with a pretrained VoteMorph model."""
import json
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from .config import LEGACY_MODEL_FIELDS, ModelConfig
from .networks import make_model
from .networks.utils import jacobian_determinant, warp_moving_with_dense_field
from .zoo import MODELS, fetch_weights


def _load(image):
    return nib.load(str(image)) if isinstance(image, (str, Path)) else image


def _array(image, dtype=np.float32):
    return np.asarray(_load(image).dataobj, dtype=dtype)


def normalize(image, mask, method):
    """Intensity normalisation used in training: robust = 1st to 99th percentile inside the mask, clipped to [0, 1]."""
    image, mask = np.asarray(image, dtype=np.float32), np.asarray(mask) > 0
    if not np.isfinite(image).all():
        raise ValueError("The image has nonfinite values")
    if not mask.any():
        raise ValueError("The foreground mask is empty")
    values = image[mask]
    if method == "none":
        return np.where(mask, image, 0).astype(np.float32)
    if method == "zscore":
        low, scale = float(values.mean()), float(values.std())
    else:
        low, high = np.percentile(values, [1, 99]) if method == "robust" else (float(values.min()), float(values.max()))
        scale = high - low
    if scale <= 1e-8:
        raise ValueError("The image has constant intensity inside the mask")
    out = (image - low) / scale
    if method == "robust":
        out = np.clip(out, 0, 1)
    return np.where(mask, out, 0).astype(np.float32)


def save_like(array, reference, path, dtype=np.float32):
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    header.set_slope_inter(1, 0)
    header.set_intent("none")
    image = nib.Nifti1Image(np.asarray(array, dtype=dtype), reference.affine, header)
    image.set_qform(reference.affine, code=1)
    image.set_sform(reference.affine, code=1)
    nib.save(image, str(path))


def dice_scores(fixed_labels, warped_labels):
    """Dice of every label that occurs in both volumes: {label: dice}."""
    fixed_labels, warped_labels = np.asarray(fixed_labels), np.asarray(warped_labels)
    scores = {}
    for label in np.intersect1d(np.unique(fixed_labels), np.unique(warped_labels)):
        if label == 0:
            continue
        a, b = fixed_labels == label, warped_labels == label
        scores[int(label)] = float(2 * np.logical_and(a, b).sum() / (a.sum() + b.sum()))
    return scores


@dataclass
class RegistrationResult:
    """Output of one registration. All arrays are on the grid of the fixed image.

    displacement: [3, X, Y, Z] in voxels. A fixed-grid voxel x takes its value from the moving image at x + u(x).
    """
    displacement: np.ndarray
    warped: np.ndarray
    jacobian: np.ndarray
    reference: nib.Nifti1Image
    seconds: float
    model: str
    warped_labels: np.ndarray | None = None
    dice: dict = field(default_factory=dict)
    mask: np.ndarray | None = None

    @property
    def folding_percent(self):
        """Percentage of all voxels with a non-positive Jacobian determinant (the measure reported in the paper)."""
        return float(100 * (self.jacobian <= 0).mean())

    @property
    def sd_log_jacobian(self):
        region = self.jacobian if self.mask is None else self.jacobian[self.mask]
        return float(np.log(np.clip(region, 1e-9, 1e9)).std())

    @property
    def displacement_mm(self):
        """Displacement in world (RAS) millimetres, [X, Y, Z, 3]."""
        return np.einsum("ab,bijk->ijka", self.reference.affine[:3, :3], self.displacement).astype(np.float32)

    def summary(self):
        out = dict(model=self.model, seconds=round(self.seconds, 3), folding_percent=self.folding_percent,
                   sd_log_jacobian=self.sd_log_jacobian,
                   mean_displacement_voxels=float(np.linalg.norm(self.displacement, axis=0).mean()))
        if self.dice:
            out.update(mean_dice=float(np.mean(list(self.dice.values()))), dice_per_label=self.dice)
        return out

    def save(self, folder, prefix="", report=False, fixed=None, moving=None):
        """Write warped image, displacement field (mm, ITK-style 5D vector NIfTI), Jacobian map and a JSON summary."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        save_like(self.warped, self.reference, folder / f"{prefix}warped.nii.gz")
        save_like(self.jacobian, self.reference, folder / f"{prefix}jacobian.nii.gz")
        header = self.reference.header.copy()
        header.set_data_dtype(np.float32)
        header.set_slope_inter(1, 0)
        header.set_intent("vector")
        nib.save(nib.Nifti1Image(self.displacement_mm[..., None, :], self.reference.affine, header),
                 str(folder / f"{prefix}displacement.nii.gz"))
        if self.warped_labels is not None:
            save_like(self.warped_labels, self.reference, folder / f"{prefix}warped_labels.nii.gz", np.int16)
        (folder / f"{prefix}summary.json").write_text(json.dumps(self.summary(), indent=2))
        if report:
            from .report import write_report
            write_report(self, folder / f"{prefix}report.html", fixed=fixed, moving=moving)
        return folder


def body_mask(image, body_hu=-500.0):
    """Body mask of a CT volume, built as for the training data: threshold, opening, largest component, closing and
    slice-wise hole filling, so that air inside the body (lungs, bowel gas) stays in the foreground.

    Images in Hounsfield units are thresholded at `body_hu`; images already clipped and scaled are thresholded at their
    lowest value."""
    from scipy import ndimage
    image = np.asarray(image)
    mask = image > (body_hu if image.min() < -1 else image.min())
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3, 3)))
    labelled, count = ndimage.label(mask)
    if count == 0:
        return image > image.min()
    sizes = ndimage.sum(mask, labelled, index=np.arange(1, count + 1))
    mask = labelled == (int(np.argmax(sizes)) + 1)
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3, 3)), iterations=2)
    mask = ndimage.binary_fill_holes(mask)
    for k in range(mask.shape[2]):
        mask[:, :, k] = ndimage.binary_fill_holes(mask[:, :, k])
    return mask


class VoteMorph:
    """A pretrained VoteMorph network with the preprocessing it was trained with."""

    def __init__(self, weights="brain-oasis", device=None):
        path = fetch_weights(weights)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if "votemorph_weights" not in payload:   # a full training checkpoint of the research code
            payload = dict(votemorph_weights=1, name=Path(path).stem, model=payload["config"]["model"],
                           preprocessing=payload["config"]["preprocessing"], state_dict=payload["state_dict"])
        self.name = weights if weights in MODELS else payload.get("name", Path(path).stem)
        self.preprocessing = payload["preprocessing"]
        self.config = ModelConfig(**{**LEGACY_MODEL_FIELDS, **payload["model"]})
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = make_model(self.config)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval().to(self.device)
        self.grid_shape = tuple(self.preprocessing["native_shape"])
        self.spacing = tuple(float(v) for v in np.linalg.norm(np.asarray(self.preprocessing["fixed_basis"]), axis=0))
        self.foreground = MODELS.get(self.name, {}).get("foreground", "nonzero")

    @property
    def parameters_millions(self):
        return sum(p.numel() for p in self.model.parameters()) / 1e6

    def _mask(self, image, mask):
        if mask is not None:
            return _array(mask) > 0
        if self.foreground == "above_min":   # CT: the body, with the air inside it, as in the training data
            return body_mask(image)
        return image != 0

    def _intensities(self, image):
        """CT models: clip Hounsfield units to the training window (data already scaled to [0, 1] are left alone)."""
        clip = MODELS.get(self.name, {}).get("clip")
        return np.clip(image, *clip) if clip and image.min() < -1 else image

    def check_grid(self, fixed, moving, strict=True):
        if fixed.shape != moving.shape or not np.allclose(fixed.affine, moving.affine, atol=1e-3):
            raise ValueError("Fixed and moving images must be on the same voxel grid (same shape and affine). "
                             "Resample the moving image onto the fixed grid first, e.g. with `votemorph prepare`.")
        if len(fixed.shape) != 3:
            raise ValueError("VoteMorph registers 3D volumes")
        spacing = np.linalg.norm(fixed.affine[:3, :3], axis=0)
        problems = []
        if tuple(fixed.shape) != self.grid_shape:
            problems.append(f"shape {tuple(fixed.shape)} differs from the training grid {self.grid_shape}")
        if not np.allclose(spacing, self.spacing, atol=0.05):
            problems.append(f"voxel size {tuple(np.round(spacing, 3))} mm differs from the training voxel size {self.spacing} mm")
        if problems:
            text = f"Model '{self.name}': " + "; ".join(problems) + "."
            if strict:
                raise ValueError(text + " Resample the images to the training grid (`votemorph prepare`), or pass "
                                        "strict=False / --no-strict to run anyway (accuracy is not guaranteed).")
            print("WARNING: " + text + " Running anyway; accuracy is not guaranteed.", flush=True)

    @torch.inference_mode()
    def register(self, fixed, moving, fixed_mask=None, moving_mask=None, moving_labels=None, fixed_labels=None,
                 symmetric=False, strict=True, precision="auto"):
        """Register `moving` to `fixed` (paths or nibabel images on one voxel grid) and return a RegistrationResult.

        symmetric: average the forward field with the exact inverse of the fixed-to-moving prediction (two passes).
        """
        import time
        fixed, moving = _load(fixed), _load(moving)
        self.check_grid(fixed, moving, strict)
        raw = {"fixed": _array(fixed), "moving": _array(moving)}
        masks = {"fixed": self._mask(raw["fixed"], fixed_mask), "moving": self._mask(raw["moving"], moving_mask)}   # before clipping
        arrays = {role: self._intensities(raw[role]) for role in raw}
        batch = {}
        for role in ("fixed", "moving"):
            normalized = normalize(arrays[role], masks[role], self.preprocessing["normalization"])
            batch[role] = torch.from_numpy(normalized)[None, None].to(self.device)
            batch[role + "_mask"] = torch.from_numpy(masks[role])[None, None].to(self.device)
        affine = torch.as_tensor(fixed.affine, dtype=torch.float32)[None].to(self.device)
        if precision == "auto":
            precision = "float32" if self.device.type == "cpu" else ("bfloat16" if torch.cuda.is_bf16_supported() else "float16")
        dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[precision]

        def forward(a, b):
            with torch.autocast(self.device.type, dtype=dtype, enabled=dtype != torch.float32):
                return self.model(batch[a], batch[b], affine, compute_capacity=False,
                                  fixed_mask=batch[a + "_mask"], moving_mask=batch[b + "_mask"])
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        output = forward("fixed", "moving")
        flow = output["U_dense"].float()
        if symmetric:
            flow = 0.5 * (flow + self.model.inverse_displacement(forward("moving", "fixed")))
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        seconds = time.perf_counter() - started
        raw_moving = torch.from_numpy(np.where(masks["moving"], arrays["moving"], 0).astype(np.float32))[None, None].to(self.device)
        warped = warp_moving_with_dense_field(raw_moving, flow, padding_mode="zeros")[0, 0].cpu().numpy()
        jacobian = jacobian_determinant(flow)[0].cpu().numpy()
        result = RegistrationResult(flow[0].cpu().numpy(), warped, jacobian, fixed, seconds, self.name, mask=masks["fixed"])
        if moving_labels is not None:
            result.warped_labels = warp_labels(_array(moving_labels, np.int64), result.displacement, self.device)
            if fixed_labels is not None:
                result.dice = dice_scores(_array(fixed_labels, np.int64), result.warped_labels)
        return result


def warp_labels(labels, displacement, device="cpu"):
    """Warp an integer label map with a voxel displacement (nearest neighbour)."""
    labels = torch.as_tensor(np.asarray(labels).astype(np.float32))[None, None].to(device)
    field = torch.as_tensor(np.asarray(displacement, dtype=np.float32))[None].to(device)
    out = warp_moving_with_dense_field(labels, field, mode="nearest", padding_mode="zeros")
    return np.rint(out[0, 0].cpu().numpy()).astype(np.int32)


def warp(image, displacement, labels=False, device="cpu"):
    """Apply a displacement to another image on the same grid.

    displacement: the saved `displacement.nii.gz`, or a voxel-unit array [3, X, Y, Z] (`result.displacement`).
    """
    reference = _load(image)
    if isinstance(displacement, (str, Path)) and str(displacement).endswith((".nii", ".nii.gz")):
        saved = nib.load(str(displacement))   # world millimetres, [X, Y, Z, 1, 3]
        mm = np.asarray(saved.dataobj, dtype=np.float32).reshape(*saved.shape[:3], 3)
        field = np.einsum("ab,ijkb->aijk", np.linalg.inv(saved.affine[:3, :3]), mm)
    else:
        field = np.load(displacement) if isinstance(displacement, (str, Path)) else np.asarray(displacement)
    if field.shape != (3, *reference.shape):
        raise ValueError(f"Displacement shape {field.shape} does not match the image grid {reference.shape}")
    if labels:
        return warp_labels(_array(reference, np.int64), field, device)
    data = torch.from_numpy(_array(reference))[None, None].to(device)
    out = warp_moving_with_dense_field(data, torch.from_numpy(field.astype(np.float32))[None].to(device), padding_mode="zeros")
    return out[0, 0].cpu().numpy()


_CACHE = {}


def load_model(weights="brain-oasis", device=None):
    """Load a pretrained model once and reuse it: `load_model('brain-oasis').register(fixed, moving)`."""
    key = (str(weights), str(device))
    if key not in _CACHE:
        _CACHE[key] = VoteMorph(weights, device)
    return _CACHE[key]


def register(fixed, moving, model="brain-oasis", device=None, **options):
    """Register `moving` to `fixed` with a pretrained model; see VoteMorph.register for the options."""
    return load_model(model, device).register(fixed, moving, **options)
