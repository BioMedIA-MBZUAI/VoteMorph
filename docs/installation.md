# Installation

## Requirements

- Python 3.10 or newer
- PyTorch 2.1 or newer (install the build that matches your CUDA version from [pytorch.org](https://pytorch.org) first)
- A GPU with about 12 GB of memory is recommended. Registration also runs on the CPU with `--device cpu`, but takes minutes instead of seconds.

## Install

```bash
pip install votemorph
```

Optional extras:

| Extra | Adds | Needed for |
| --- | --- | --- |
| `report` | matplotlib | `--report` (HTML report) |
| `prepare` | antspyx | `--align` (affine pre-alignment) |
| `all` | both | |

```bash
pip install "votemorph[all]"
```

From a clone, for development:

```bash
git clone https://github.com/BioMedIA-MBZUAI/VoteMorph.git
cd VoteMorph
pip install -e ".[all,test]"
pytest
```

## Pretrained weights

Weights are downloaded on first use into `~/.cache/votemorph`. To choose another folder, or to work offline, set `VOTEMORPH_HOME` to a folder that holds the weight files:

```bash
votemorph download all            # fetch all four models now
export VOTEMORPH_HOME=/data/votemorph_weights
```

Check the installation:

```bash
votemorph --version
votemorph models
```
