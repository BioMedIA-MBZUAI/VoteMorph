"""Train VoteMorph from scratch or fine-tune a pretrained model on your own images (unsupervised).

    votemorph train --data /data/my_dataset --out runs/my_model --init brain-oasis     # fine-tune
    votemorph train --data /data/my_dataset --out runs/my_model                        # from scratch

Data folder:
    imagesTr/    training images (NIfTI), all on one voxel grid                         required
    masksTr/     foreground masks with the same file names                              optional (default: non-zero voxels)
    imagesVal/   validation images                                                      optional (default: some training subjects are held out)
    masksVal/, labelsVal/   masks and label maps of the validation images               optional
With labelsVal the best model is chosen by validation Dice, otherwise by the validation loss.
Labels are never used for training.
"""
import csv
import itertools
import json
import random
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from .api import VoteMorph, body_mask, dice_scores, normalize, warp_labels
from .config import LEGACY_MODEL_FIELDS, LossConfig, ModelConfig
from .networks import make_model
from .networks.losses import RegistrationLoss
from .networks.utils import jacobian_determinant
from .zoo import fetch_weights

# Architecture and loss of the paper (the OASIS model). Fine-tuning takes both from the pretrained weights instead.
PAPER_MODEL = dict(model="votemorph_coarsetofinest_svf", feat_ch=48, base_ch=24, feature_scale=1, stage_fusion="all",
                   refine_head="cnn", coarse_stride=8, fine_stride=4, finer_stride=2)
PAPER_LOSS = dict(sim_loss="lncc", lncc_window=9, lam_sim=1.0, lam_aux_sim=0.25, lam_diff=30.0, lam_bend=0.01, lam_jac=0.02,
                  lam_cap=0.005, lam_dice=0.0, dice_loss="final", lam_sym=1.0)


def _files(folder):
    return sorted(p for p in Path(folder).iterdir() if p.name.endswith((".nii", ".nii.gz")) and not p.name.startswith("."))


class PairData:
    """Volumes of one split, normalised once and kept in memory; pairs are (fixed index, moving index)."""

    def __init__(self, root, split, normalization, foreground, grid=None, names=None, labels=False):
        root = Path(root)
        files = _files(root / f"images{split}")
        if names is not None:
            files = [f for f in files if f.name in names]
        if len(files) < 2:
            raise ValueError(f"{root / ('images' + split)} needs at least two images")
        self.names, self.images, self.masks, self.labels = [], [], [], []
        self.affine = None
        for path in files:
            image = nib.load(str(path))
            if self.affine is None:
                self.affine, self.shape = image.affine, image.shape
                if grid is not None and (tuple(grid[0]) != tuple(image.shape) or not np.allclose(grid[1], image.affine, atol=1e-3)):
                    raise ValueError(f"{path} is not on the grid of the training images")
            if image.shape != self.shape or not np.allclose(image.affine, self.affine, atol=1e-3):
                raise ValueError(f"{path.name} is not on the same voxel grid as {files[0].name}. All images must share one "
                                 "grid; resample them first (see `votemorph prepare`).")
            data = np.asarray(image.dataobj, dtype=np.float32)
            mask_path = root / f"masks{split}" / path.name
            if mask_path.is_file():
                mask = np.asarray(nib.load(str(mask_path)).dataobj) > 0
            else:
                mask = np.ones(data.shape, bool) if foreground == "all" else (body_mask(data) if foreground == "above_min" else data != 0)
            self.names.append(path.name)
            self.images.append(torch.from_numpy(normalize(data, mask, normalization)))
            self.masks.append(torch.from_numpy(mask))
            if labels:
                self.labels.append(np.asarray(nib.load(str(root / f"labels{split}" / path.name)).dataobj).astype(np.int32))
        self.pairs = list(itertools.permutations(range(len(self.names)), 2))

    def batch(self, pair, device):
        fixed, moving = pair
        out = {"affine": torch.as_tensor(self.affine, dtype=torch.float32)[None].to(device)}
        for role, index in (("fixed", fixed), ("moving", moving)):
            out[role] = self.images[index][None, None].to(device)
            out[role + "_mask"] = self.masks[index][None, None].to(device)
        return out


def _save_release(path, name, model, model_config, loss_config, preprocessing, epoch, score):
    torch.save(dict(votemorph_weights=1, name=name, model=model_config.to_dict(), loss=loss_config.to_dict(),
                    preprocessing=preprocessing, epoch=epoch, score=score, state_dict=model.state_dict()), path)


def train(data, out, init=None, epochs=200, lr=None, pairs_per_epoch=500, val_pairs=30, patience=10,
          device=None, seed=42, resume=True, precision="auto", foreground="nonzero", normalization=None,
          strides=None, lam_diff=None, lam_sym=None, lncc_window=None, base_ch=None, feat_ch=None, log=print):
    """Train or fine-tune VoteMorph; returns the path of the best weights (usable as `--model`).

    init: None trains from scratch with the paper's architecture; a model name or weights file fine-tunes it.
    lr: default 3e-4 from scratch, 1e-4 for fine-tuning.
    pairs_per_epoch: training pairs drawn at random per epoch (all ordered pairs if there are fewer).
    strides, lam_diff, lam_sym, lncc_window, base_ch, feat_ch: override the configuration. A fine-tuned model keeps
    its architecture, so strides, base_ch and feat_ch are for training from scratch only.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)

    pretrained = None
    if init:
        pretrained = torch.load(fetch_weights(init), map_location="cpu", weights_only=True)
        if "votemorph_weights" not in pretrained:
            raise ValueError("--init needs a VoteMorph weights file (a released model or best.pt of `votemorph train`)")
        if strides or base_ch or feat_ch:
            raise ValueError("A fine-tuned model keeps its architecture: strides, base_ch and feat_ch cannot be changed")
        model_settings = {**LEGACY_MODEL_FIELDS, **pretrained["model"]}
        loss_settings = dict(pretrained.get("loss") or PAPER_LOSS)
        normalization = normalization or pretrained["preprocessing"]["normalization"]
    else:
        model_settings, loss_settings = dict(PAPER_MODEL), dict(PAPER_LOSS)
        if strides:
            model_settings.update(zip(("coarse_stride", "fine_stride", "finer_stride"), strides))
        model_settings.update({k: v for k, v in (("base_ch", base_ch), ("feat_ch", feat_ch)) if v})
        normalization = normalization or "robust"
    loss_settings.update({k: v for k, v in (("lam_diff", lam_diff), ("lam_sym", lam_sym), ("lncc_window", lncc_window)) if v is not None})
    loss_settings["lam_dice"] = 0.0
    model_config, loss_config = ModelConfig(**model_settings), LossConfig(**loss_settings)
    lr = lr or (1e-4 if init else 3e-4)

    data = Path(data)
    log(f"Reading images from {data} ...")
    has_val = (data / "imagesVal").is_dir()
    if has_val:
        training = PairData(data, "Tr", normalization, foreground)
        use_labels = (data / "labelsVal").is_dir()
        validation = PairData(data, "Val", normalization, foreground, grid=(training.shape, training.affine), labels=use_labels)
    else:   # hold out the last subjects (at least two, about 15%)
        names = [p.name for p in _files(data / "imagesTr")]
        held = max(2, round(0.15 * len(names)))
        if len(names) - held < 2:
            raise ValueError("At least four training images are needed to hold out a validation set; or provide imagesVal/")
        use_labels = (data / "labelsTr").is_dir()
        training = PairData(data, "Tr", normalization, foreground, names=set(names[:-held]))
        validation = PairData(data, "Tr", normalization, foreground, names=set(names[-held:]), labels=use_labels)
    stride = max(model_config.coarse_stride, model_config.fine_stride, model_config.finer_stride)
    if any(s < 2 * stride for s in training.shape):
        raise ValueError(f"Image shape {training.shape} is too small for node strides up to {stride}")
    rng = random.Random(seed)
    val_list = validation.pairs if len(validation.pairs) <= val_pairs else rng.sample(validation.pairs, val_pairs)
    preprocessing = dict(prealign="none", normalization=normalization, native_shape=list(training.shape),
                         fixed_basis=np.asarray(training.affine)[:3, :3].tolist())
    monitor = "dice" if use_labels else "loss"
    log(f"{len(training.names)} training images ({len(training.pairs)} ordered pairs, {min(pairs_per_epoch, len(training.pairs))} per epoch), "
        f"{len(validation.names)} validation images ({len(val_list)} pairs); grid {training.shape}; "
        f"{'fine-tuning ' + str(init) if init else 'training from scratch'}; best model chosen by validation {monitor}")

    model = make_model(model_config).to(device)
    if pretrained:
        model.load_state_dict(pretrained["state_dict"], strict=True)
    criterion = RegistrationLoss(loss_config, 2, model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, cooldown=2, min_lr=1e-6)
    if precision == "auto":
        precision = "float32" if device.type == "cpu" else ("bfloat16" if torch.cuda.is_bf16_supported() else "float16")
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[precision]
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and dtype == torch.float16)
    name = out.name
    start, best, stale, history = 0, -float("inf"), 0, []
    settings = dict(data=str(data), init=str(init) if init else None, epochs=epochs, lr=lr, pairs_per_epoch=pairs_per_epoch,
                    seed=seed, monitor=monitor, model=model_config.to_dict(),
                    loss=loss_config.to_dict(), preprocessing=preprocessing)
    (out / "config.json").write_text(json.dumps(settings, indent=2))
    last = out / "last.pt"
    if resume and last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(state["state_dict"]), optimizer.load_state_dict(state["optimizer"]), scheduler.load_state_dict(state["scheduler"])
        start, best, stale, history = state["epoch"], state["best"], state["stale"], state["history"]
        rng.setstate(tuple(tuple(x) if isinstance(x, list) else x for x in state["rng"]))
        log(f"Resuming after epoch {start} (best validation score so far {best:.4f})")

    def forward(batch, capacity):
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            return model(batch["fixed"], batch["moving"], batch["affine"], compute_capacity=capacity,
                         fixed_mask=batch["fixed_mask"], moving_mask=batch["moving_mask"])

    for epoch in range(start + 1, epochs + 1):
        model.train(), criterion.train()
        pairs = training.pairs if len(training.pairs) <= pairs_per_epoch else rng.sample(training.pairs, pairs_per_epoch)
        pairs = rng.sample(pairs, len(pairs))
        started, total = time.perf_counter(), 0.0
        for step, pair in enumerate(pairs, 1):
            batch = training.batch(pair, device)
            optimizer.zero_grad(set_to_none=True)
            losses = criterion(forward(batch, loss_config.lam_cap > 0), batch, None)
            if not torch.isfinite(losses["total"]):
                raise FloatingPointError("The training loss is not finite; lower the learning rate")
            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer), scaler.update()
            total += float(losses["total"].detach())
            if step % 50 == 0 or step == len(pairs):
                log(f"  epoch {epoch} step {step}/{len(pairs)} loss {total / step:.4f}")
        train_loss, train_seconds = total / len(pairs), time.perf_counter() - started

        model.eval(), criterion.eval()
        val_loss, dices, folds = [], [], []
        with torch.inference_mode():
            for pair in val_list:
                batch = validation.batch(pair, device)
                output = forward(batch, False)
                val_loss.append(float(criterion(output, batch, None)["total"]))
                flow = output["U_dense"].float()
                folds.append(float(100 * (jacobian_determinant(flow) <= 0).float().mean()))
                if use_labels:
                    warped = warp_labels(validation.labels[pair[1]], flow[0].cpu().numpy(), device)
                    scores = dice_scores(validation.labels[pair[0]], warped)
                    if scores:
                        dices.append(float(np.mean(list(scores.values()))))
        val_loss, fold = float(np.mean(val_loss)), float(np.mean(folds))
        dice = float(np.mean(dices)) if dices else None
        score = dice if monitor == "dice" else -val_loss
        scheduler.step(score)
        improved = score > best + 1e-4
        if improved:
            best, stale = score, 0
            _save_release(out / "best.pt", name, model, model_config, loss_config, preprocessing, epoch, score)
        else:
            stale += 1
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, val_dice=dice, val_folded_percent=fold,
                            lr=optimizer.param_groups[0]["lr"], seconds=train_seconds, best=improved))
        with open(out / "history.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader(), writer.writerows(history)
        torch.save(dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        epoch=epoch, best=best, stale=stale, history=history, rng=list(rng.getstate())), last)
        log(f"Epoch {epoch}/{epochs}: train loss {train_loss:.4f} | validation loss {val_loss:.4f}"
            + (f", Dice {100 * dice:.2f}%" if dice is not None else "") + f", folded {fold:.3f}% | "
            + ("new best" if improved else f"no improvement for {stale} epoch(s)")
            + f" | {train_seconds / 60:.1f} min")
        if stale >= patience:
            log(f"Stopping early: no improvement for {patience} epochs")
            break
    if not (out / "best.pt").is_file():
        raise RuntimeError("Training produced no finite validation score; check the data and the settings")
    log(f"Best weights: {out / 'best.pt'}\nUse them with: votemorph register --model {out / 'best.pt'} --fixed ... --moving ... --out ...")
    return out / "best.pt"


def finetune(data, out, init="brain-oasis", **options):
    """Fine-tune a pretrained model on your images; same options as `train`."""
    return train(data, out, init=init, **options)
