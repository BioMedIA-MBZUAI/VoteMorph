# Pretrained models

| Model | Task | Training data | Grid | Parameters |
| --- | --- | --- | --- | --- |
| `brain-oasis` | Inter-subject brain T1-weighted MRI | OASIS, Learn2Reg release: 314 training pairs | 160×224×192 voxels, 1 mm | 4.95 M |
| `brain-lpba40` | Inter-subject brain T1-weighted MRI | LPBA40: 552 training pairs | 160×192×160 voxels, 1 mm | 4.95 M |
| `brain-mindboggle` | Inter-subject brain T1-weighted MRI | Mindboggle-101 (NKI-RS-22, NKI-TRT-20): 1056 training pairs | 160×192×160 voxels, 1 mm | 4.95 M |
| `abdomen-ct` | Inter-subject abdominal CT | Learn2Reg Abdomen CT-CT: 240 training pairs | 192×160×256 voxels, 2 mm | 4.95 M |

All four share one architecture: three graph levels, lattice fusion, a dense residual head and stationary velocity fields. They differ in the training data, the node spacing (8/4/2 voxels for OASIS and Mindboggle-101, 16/8/4 for LPBA40 and CT) and the weight of the smoothness term. They were trained without segmentation labels.

## What each model expects

- **`brain-oasis`**: skull-stripped, bias-corrected T1-weighted images that are affinely aligned to a common space, as in the Learn2Reg OASIS release.
- **`brain-lpba40`**: skull-stripped images rigidly aligned to MNI305 (the LPBA40 delineation space), cropped to the grid.
- **`brain-mindboggle`**: skull-stripped images affinely aligned to MNI152, cropped to the grid.
- **`abdomen-ct`**: abdominal CT at 2 mm. Hounsfield units are clipped to [-300, 300] automatically.

Intensities are normalised inside the foreground mask to the 1st to 99th percentile range, as in training.

## Test results

Mean over the test pairs and over three training seeds (the released weights are the seed-42 models).

| Model | Test pairs | Dice (%) | HD95 (mm) | Folded voxels (%) |
| --- | --- | --- | --- | --- |
| `brain-oasis` | 19 | 82.78 | 1.66 | 0.008 |
| `brain-lpba40` | 90 | 72.64 | 5.18 | 0.001 |
| `brain-mindboggle` | 380 | 68.36 | 4.60 | 0.052 |
| `abdomen-ct` | 45 | 53.00 (13 organs), 81.30 (4 large organs) | 25.01 | 0.017 |

## Which model for my data?

For skull-stripped adult brain T1-weighted images at 1 mm, start with `brain-oasis`. The models were not evaluated on other contrasts, on images with a skull, on pathology with large lesions, or on other body regions. Always look at the report.
