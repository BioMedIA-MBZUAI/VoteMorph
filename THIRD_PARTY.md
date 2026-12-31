# Third-party code

The folders under `research/Baseline_Comparison` wrap public implementations of the comparison methods in one training
and evaluation protocol. The wrappers (training loop, evaluation, configuration, tests) are part of VoteMorph and fall
under its license. The network code of each method remains the work of its authors and stays under their terms.
Please cite the original papers when you use these methods.

## Code included here, with the license of its source

The license texts are in `research/Baseline_Comparison/LICENSES/`.

| Folder | Method | Source | License |
| --- | --- | --- | --- |
| `TransMorph` | TransMorph and its variants (Chen et al.) | [TransMorph repository](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration) | MIT (`TransMorph_LICENSE.txt`); its Swin Transformer parts: MIT (`Swin-Transformer_LICENSE.txt`) |
| `VoxelMorph`, `VoxelMorph-diff` | VoxelMorph (Balakrishnan et al.; Dalca et al.) | baseline folder of the TransMorph repository; original: [voxelmorph](https://github.com/voxelmorph/voxelmorph) | MIT (`TransMorph_LICENSE.txt`); original: Apache-2.0 (`VoxelMorph_LICENSE.md`) |
| `CycleMorph` | CycleMorph (Kim et al.) | baseline folder of the TransMorph repository; original: [MEDIA_CycleMorph](https://github.com/jongcye/MEDIA_CycleMorph), which has no license file | MIT as distributed in the TransMorph repository (`TransMorph_LICENSE.txt`) |
| `MIDIR` | MIDIR (Qiu et al.) | baseline folder of the TransMorph repository; original: [midir](https://github.com/qiuhuaqi/midir) | MIT (`MIDIR_LICENSE.txt`) |
| `Baseline_Transformers` | ViT-V-Net, PVT, nnFormer | baseline folder of the TransMorph repository; originals: [ViT-V-Net](https://github.com/junyuchen245/ViT-V-Net_for_3D_Image_Registration_Pytorch), [PVT](https://github.com/whai362/PVT), [nnFormer](https://github.com/282857341/nnFormer) | MIT (`ViT-V-Net_LICENSE.txt`), Apache-2.0 (`PVT_LICENSE.txt`), MIT (`nnFormer_LICENSE.txt`) |
| `LDDMM` | LDDMM (`torch_lddmm.py`) | baseline folder of the TransMorph repository; original: [torch-lddmm](https://github.com/brianlee324/torch-lddmm) | Apache-2.0 (`torch-lddmm_LICENSE.txt`) |
| `GMF` | GMF (Zhang et al.) | written for this project from the paper; no official code exists | VoteMorph license |

## Code not included: downloaded from the authors

The repositories of these five methods have no license file, so their network code is not redistributed here. The
script `research/Baseline_Comparison/fetch_upstream.py` downloads the files from the authors at the commit used for
the paper, applies the small changes recorded in `<folder>/UPSTREAM.json` and `<folder>/upstream.patch`, and checks
the result against recorded checksums.

| Folder | Method | Authors' repository | Commit |
| --- | --- | --- | --- |
| `ModeTv2` | ModeT / ModeTv2 (Wang et al.) | [ZAX130/ModeTv2](https://github.com/ZAX130/ModeTv2) | `aa91fa1` |
| `GroupMorph` | GroupMorph (Tan et al.) | [TVayne/GroupMorph](https://github.com/TVayne/GroupMorph) | `44b2406` |
| `UTSRMorph` | UTSRMorph (Zhang et al.) | [Runshi-Zhang/UTSRMorph](https://github.com/Runshi-Zhang/UTSRMorph) | `7c9508d` |
| `TransMatch` | TransMatch (Chen et al.) | [tzayuan/TransMatch_TMI](https://github.com/tzayuan/TransMatch_TMI) | `cb30a9c` |
| `OTMorph` | OTMorph (Kim et al.) | [boahK/OTMorph](https://github.com/boahK/OTMorph) | `5e22b2b` |

## External tools

`SyN`, `NiftyReg`, and `deedsBCV` are wrappers that call the external tools (ANTs, NiftyReg, deedsBCV), which must be
installed separately. `uniGradICON` is a wrapper around the `unigradicon` package (Apache-2.0); its weights are not
included.
