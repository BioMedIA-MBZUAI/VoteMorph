# Training and fine-tuning

`votemorph train` trains on your own images without labels. With `--init` it starts from a pretrained model (fine-tuning); without it, it trains from scratch with the architecture and loss of the paper.

## 1. Prepare a data folder

```
my_dataset/
    imagesTr/     training images (NIfTI)                              required
    masksTr/      foreground masks, same file names                    optional
    imagesVal/    validation images                                    optional
    masksVal/     their masks                                          optional
    labelsVal/    their label maps                                     optional
```

- All images must be on **one voxel grid** (same shape and affine) and roughly aligned (rigid or affine). `votemorph prepare` resamples images to the grid of a pretrained model.
- Without `masksTr/`, the foreground is the non-zero voxels (`--foreground above_min` for CT, `all` for everything).
- Without `imagesVal/`, about 15% of the training subjects (at least two) are held out for validation.
- With `labelsVal/`, the best epoch is the one with the highest validation Dice. Without labels it is the one with the lowest validation loss. Labels are never used for training.

Every ordered pair of training images is a training pair, and `--pairs-per-epoch` of them (default 500) are drawn at random in each epoch.

## 2a. Fine-tune a pretrained model

```bash
votemorph train --data my_dataset --out runs/my_model --init brain-oasis --epochs 50
```

```python
import votemorph
best = votemorph.finetune("my_dataset", "runs/my_model", init="brain-oasis", epochs=50)
```

The architecture, the loss weights and the intensity normalisation come from the pretrained model; the learning rate defaults to 1e-4. Your grid may differ from the grid the model was trained on. Pick the model whose data are closest to yours (`votemorph models`).

## 2b. Train from scratch

```bash
votemorph train --data my_dataset --out runs/my_model --strides 8,4,2 --lam-diff 30
```

```python
best = votemorph.train("my_dataset", "runs/my_model", strides=(8, 4, 2), lam_diff=30)
```

| Option | Meaning | Values in the paper |
| --- | --- | --- |
| `--strides` | Node spacing of the three levels, in voxels | 8,4,2 (OASIS, Mindboggle-101); 16,8,4 (LPBA40, abdominal CT) |
| `--lam-diff` | Weight of the smoothness term; higher is smoother | 30 (OASIS, LPBA40), 10 (Mindboggle-101), 5 (abdominal CT) |
| `--lncc-window` | Window of the local correlation | 9 (OASIS, LPBA40), 7 (Mindboggle-101, CT) |
| `--lam-sym` | Weight of the symmetric similarity term | 1 |
| `--lr` | Learning rate | 3e-4 |
| `--epochs`, `--patience` | Epoch limit and early stopping | 200, 10 |

## 3. Use the trained model

The run folder holds:

| File | Content |
| --- | --- |
| `best.pt` | The trained model. Pass it wherever a model name is accepted. |
| `last.pt` | State of the last epoch. Running the same command again continues from it (`--no-resume` starts over). |
| `history.csv` | Loss, validation Dice or loss, folded voxels and learning rate per epoch. |
| `config.json` | All settings of the run. |

```bash
votemorph register --model runs/my_model/best.pt --fixed a.nii.gz --moving b.nii.gz --out result/
```

## Notes

- **Memory.** Training on a 160×224×192 grid needs a GPU with about 24 GB; smaller grids and larger strides need less.
- **Folding.** The percentage of folded voxels on the validation pairs is logged every epoch. If it is too high, raise `--lam-diff`.
- **Scope.** This command covers unsupervised training of the final model. The ablations, the semi-supervised setting and the baselines of the paper are run with the research code; see [Reproducing the paper](reproduce.md).
