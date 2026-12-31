import os, glob
import torch, sys
from torch.utils.data import Dataset
from .data_utils import pkload
import matplotlib.pyplot as plt

import numpy as np


from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset


class JHUBrainDataset(Dataset):
    def __init__(
        self,
        pairs,
        root_dir,
        images_dir,
        masks_dir,
        labels_dir,
        transforms=None,
    ):
        self.pairs = pairs
        self.root_dir = Path(root_dir)
        self.images_dir = self.root_dir / images_dir
        self.masks_dir = self.root_dir / masks_dir
        self.labels_dir = self.root_dir / labels_dir
        self.transforms = transforms

    def _load_volume(self, path):
        return np.asanyarray(nib.load(str(path)).dataobj)

    def _load_subject(self, filename):
        image = self._load_volume(self.images_dir / filename)
        mask = self._load_volume(self.masks_dir / filename)
        labels = self._load_volume(self.labels_dir / filename)

        if image.shape != mask.shape or image.shape != labels.shape:
            raise ValueError(
                f"Image, brain mask, and labels have different shapes: {filename}"
            )

        image = np.where(mask > 0, image, 0).astype(np.float32)
        image = image[None, ...]
        labels = labels[None, ...]

        if self.transforms is not None:
            image, labels = self.transforms([image, labels])

        return (
            torch.from_numpy(np.ascontiguousarray(image)),
            torch.from_numpy(np.ascontiguousarray(labels)),
        )

    def __getitem__(self, index):
        pair = self.pairs[index]
        moving, _ = self._load_subject(pair["moving"])
        fixed, _ = self._load_subject(pair["fixed"])
        return moving, fixed

    def __len__(self):
        return len(self.pairs)


class JHUBrainInferDataset(Dataset):
    def __init__(
        self,
        pairs,
        root_dir,
        images_dir,
        masks_dir,
        labels_dir,
        transforms=None,
    ):
        self.pairs = pairs
        self.root_dir = Path(root_dir)
        self.images_dir = self.root_dir / images_dir
        self.masks_dir = self.root_dir / masks_dir
        self.labels_dir = self.root_dir / labels_dir
        self.transforms = transforms

    def _load_volume(self, path):
        return np.asanyarray(nib.load(str(path)).dataobj)

    def _load_subject(self, filename):
        image = self._load_volume(self.images_dir / filename)
        mask = self._load_volume(self.masks_dir / filename)
        labels = self._load_volume(self.labels_dir / filename)

        if image.shape != mask.shape or image.shape != labels.shape:
            raise ValueError(
                f"Image, brain mask, and labels have different shapes: {filename}"
            )

        image = np.where(mask > 0, image, 0).astype(np.float32)
        image = image[None, ...]
        labels = labels[None, ...]

        if self.transforms is not None:
            image, labels = self.transforms([image, labels])

        image = torch.from_numpy(np.ascontiguousarray(image))
        labels = torch.from_numpy(np.ascontiguousarray(labels))        
        return image, labels

    def __getitem__(self, index):
        pair = self.pairs[index]
        moving, moving_labels = self._load_subject(pair["moving"])
        fixed, fixed_labels = self._load_subject(pair["fixed"])
        return moving, fixed, moving_labels, fixed_labels

    def __len__(self):
        return len(self.pairs)