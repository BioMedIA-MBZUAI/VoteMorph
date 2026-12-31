"""Tests that need no pretrained weights: a small random model, synthetic volumes."""
import nibabel as nib
import numpy as np
import pytest
import torch

import votemorph
from votemorph.api import VoteMorph, dice_scores, normalize, warp
from votemorph.config import ModelConfig
from votemorph.networks import make_model
from votemorph.prepare import conform


def blob(shape, centre, radius=9.0):
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"))
    distance = np.sqrt(((grid - np.asarray(centre)[:, None, None, None]) ** 2).sum(0))
    return np.clip(1.5 - distance / radius, 0, 1).astype(np.float32)


@pytest.fixture
def tiny(tmp_path):
    """A weights file of an untrained small model with the final architecture switches on."""
    shape = (32, 32, 32)
    config = ModelConfig(model="votemorph_coarsetofinest_svf", base_ch=4, feat_ch=8, heads=2, depth=2, coarse_k=4, fine_k=4,
                         finer_k=4, stage_fusion="all", fusion_ch=4, refine_head="cnn", refine_ch=4, svf_steps=3)
    torch.manual_seed(0)
    payload = dict(votemorph_weights=1, name="tiny", model=config.to_dict(), state_dict=make_model(config).state_dict(),
                   preprocessing=dict(prealign="none", normalization="robust", native_shape=list(shape), fixed_basis=np.eye(3).tolist()))
    path = tmp_path / "tiny.pt"
    torch.save(payload, path)
    return path, shape


def test_register_and_save(tiny, tmp_path):
    path, shape = tiny
    affine = np.eye(4)
    fixed = nib.Nifti1Image(blob(shape, (16, 16, 16)), affine)
    moving = nib.Nifti1Image(blob(shape, (18, 15, 16)), affine)
    labels = nib.Nifti1Image((blob(shape, (18, 15, 16)) > 0.5).astype(np.int16), affine)
    model = VoteMorph(str(path), device="cpu")
    result = model.register(fixed, moving, moving_labels=labels, fixed_labels=labels)
    assert result.displacement.shape == (3, *shape) and np.isfinite(result.displacement).all()
    assert result.warped.shape == shape and result.jacobian.shape == shape
    assert 0 <= result.folding_percent <= 100 and 1 in result.dice
    out = result.save(tmp_path / "out")
    for name in ("warped.nii.gz", "displacement.nii.gz", "jacobian.nii.gz", "warped_labels.nii.gz", "summary.json"):
        assert (out / name).is_file()
    # the saved field reproduces the warped labels
    again = warp(labels, str(out / "displacement.nii.gz"), labels=True)
    assert (again == result.warped_labels).mean() > 0.999


def test_grid_is_checked(tiny):
    path, shape = tiny
    model = VoteMorph(str(path), device="cpu")
    other = nib.Nifti1Image(blob((32, 32, 40), (16, 16, 16)), np.eye(4))
    with pytest.raises(ValueError, match="training grid"):
        model.register(other, other)
    moved = nib.Nifti1Image(blob(shape, (16, 16, 16)), np.diag([1, 1, 1, 1.0]) + np.eye(4, k=3) * 0)
    shifted = nib.Nifti1Image(blob(shape, (16, 16, 16)), np.array([[1, 0, 0, 5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]))
    with pytest.raises(ValueError, match="same voxel grid"):
        model.register(moved, shifted)


def test_normalize_and_dice():
    image = np.linspace(0, 100, 1000, dtype=np.float32).reshape(10, 10, 10)
    out = normalize(image, image > 10, "robust")
    assert out.min() == 0 and out.max() == 1 and (out[image <= 10] == 0).all()
    a = np.zeros((8, 8, 8), int)
    a[2:6] = 1
    assert dice_scores(a, a) == {1: 1.0}


def test_conform_reaches_model_grid():
    image = nib.Nifti1Image(np.random.rand(90, 110, 90).astype(np.float32), np.diag([2.0, 2.0, 2.0, 1.0]))
    out = conform(image, "brain-oasis")
    assert out.shape == (160, 224, 192)
    assert np.allclose(np.linalg.norm(out.affine[:3, :3], axis=0), 1.0)
    # the centre of the volume stays where it was in world space
    centre = lambda im: im.affine @ np.append((np.asarray(im.shape) - 1) / 2, 1)
    assert np.allclose(centre(out), centre(nib.as_closest_canonical(image)), atol=1e-4)


def test_model_registry():
    assert set(votemorph.available_models()) == {"brain-oasis", "brain-lpba40", "brain-mindboggle", "abdomen-ct"}
    with pytest.raises(ValueError):
        votemorph.fetch_weights("no-such-model")


def test_train_then_register(tmp_path):
    """A few steps of training from scratch on synthetic blobs, resume, and use of the trained weights."""
    from votemorph.train import train
    shape, data = (32, 32, 32), tmp_path / "data"
    (data / "imagesTr").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(5):
        centre = 16 + rng.uniform(-2, 2, 3)
        nib.save(nib.Nifti1Image(blob(shape, centre), np.eye(4)), str(data / "imagesTr" / f"s{i}.nii.gz"))
    options = dict(pairs_per_epoch=3, val_pairs=2, device="cpu", strides=(8, 4, 2), base_ch=4, feat_ch=8, log=lambda *_: None)
    best = train(data, tmp_path / "run", epochs=1, **options)
    assert best.is_file() and (tmp_path / "run" / "history.csv").is_file()
    train(data, tmp_path / "run", epochs=2, **options)   # resumes from last.pt
    assert len((tmp_path / "run" / "history.csv").read_text().strip().splitlines()) == 3
    tuned = train(data, tmp_path / "tuned", init=str(best), epochs=1, **{k: v for k, v in options.items() if k not in ("strides", "base_ch", "feat_ch")})
    result = VoteMorph(str(tuned), device="cpu").register(data / "imagesTr" / "s0.nii.gz", data / "imagesTr" / "s1.nii.gz")
    assert np.isfinite(result.displacement).all()
