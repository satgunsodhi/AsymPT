"""
AsymPT: Synapse Multi-Organ Dataset (RAM-cached, used by train.py)

Dataset: 30 cases, 8 organs (aorta, gallbladder, left kidney, right kidney,
         liver, pancreas, spleen, stomach); 18 training / 12 test volumes in the
         TransUNet split (train_npz/ slices, test_vol_h5/ volumes).

The notebooks use `asympt.datasets.slice_dataset.SynapseSliceDataset`, which
caches the same way and adds the adjacent-slice wrapper and held-out helpers.

Reference: https://www.synapse.org/#!Synapse:syn3193805/wiki/217789
"""

import os
import random
import re
from typing import Dict, List

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from ..utils.augmentation import apply_augmentation_pipeline

# Class labels for Synapse dataset (TransUNet 8-organ standard benchmark)
CLASSES: Dict[int, str] = {
    0: 'background',
    1: 'aorta',
    2: 'gallbladder',
    3: 'left_kidney',
    4: 'right_kidney',
    5: 'liver',
    6: 'pancreas',
    7: 'spleen',
    8: 'stomach',
}
NUM_CLASSES = 9  # 8 organs + background


class CachedSynapseDataset(Dataset):
    """
    High-performance Synapse dataset that pre-loads ALL data into RAM.

    Eliminates per-sample disk I/O and resize cost.
    Augmentations run as fast PyTorch tensor ops, keeping the GPU fed.

    Args:
        data_dir: Path to directory containing .h5 or .npz files
        img_size: Target spatial size (default: 224)
        augment: Whether to apply data augmentation
        use_advanced_augmentation: Use elastic deformation, scale-crop, cutout
    """

    NUM_CLASSES = NUM_CLASSES
    CLASSES = CLASSES

    def __init__(
        self,
        data_dir: str,
        img_size: int = 224,
        augment: bool = False,
        use_advanced_augmentation: bool = True
    ):
        super().__init__()
        self.img_size = img_size
        self.augment = augment
        self.use_advanced_augmentation = use_advanced_augmentation

        self.images: List[torch.Tensor] = []
        self.labels: List[torch.Tensor] = []
        self.cases: List[str] = []
        self.slices: List[int] = []

        self._load_and_cache(data_dir)

    def _load_and_cache(self, data_dir: str):
        """Load all data into RAM as pre-processed tensors."""

        files = sorted([
            os.path.join(data_dir, f)
            for f in os.listdir(data_dir)
            if f.endswith('.h5') or f.endswith('.npz')
        ]) if os.path.exists(data_dir) else []

        if not files:
            raise FileNotFoundError(f"No .h5 or .npz files found directly in {data_dir}")

        print(f'Pre-loading {len(files)} files from {data_dir}...')

        for fpath in files:
            fname = os.path.basename(fpath)
            if fpath.endswith('.h5'):
                cid = fname.replace('.npy.h5', '').replace('.h5', '')
                with h5py.File(fpath, 'r') as f:
                    imgs = f['image'][:]
                    lbls = f['label'][:]
                for i in range(imgs.shape[0]):
                    self._add_sample(imgs[i], lbls[i], cid, i)
            else:
                name = fname.replace('.npz', '')
                cid = name.split('_')[0]
                s_match = re.search(r'slice(\d+)', name)
                s_idx = int(s_match.group(1)) if s_match else 0
                with np.load(fpath) as data:
                    self._add_sample(data['image'], data['label'], cid, s_idx)

        print(f'  Cached {len(self.images)} slices (pre-resized to {self.img_size}x{self.img_size})')

    def _add_sample(self, image: np.ndarray, label: np.ndarray, cid: str = 'case0001', s_idx: int = 0):
        """Convert, resize, normalize, and cache a single sample."""

        # To tensor
        image = torch.tensor(image, dtype=torch.float32)
        if image.ndim == 2:
            image = image.unsqueeze(0)
        image = image.repeat(3, 1, 1) if image.shape[0] == 1 else image
        label = torch.tensor(label, dtype=torch.long)

        # Pre-resize
        if image.shape[-2:] != (self.img_size, self.img_size):
            image = F.interpolate(
                image.unsqueeze(0),
                size=(self.img_size, self.img_size),
                mode='bilinear', align_corners=False
            ).squeeze(0)
            label = F.interpolate(
                label.unsqueeze(0).unsqueeze(0).float(),
                size=(self.img_size, self.img_size),
                mode='nearest'
            ).squeeze(0).squeeze(0).long()

        # Pre-normalize (z-score)
        mean = image.mean()
        std = image.std() + 1e-8
        image = (image - mean) / std

        self.images.append(image)
        self.labels.append(label)
        self.cases.append(cid)
        self.slices.append(int(s_idx))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        image = self.images[idx].clone()
        label = self.labels[idx].clone()

        if self.augment:
            if self.use_advanced_augmentation:
                # Full augmentation pipeline from asympt/utils/augmentation.py
                image, label = apply_augmentation_pipeline(
                    image, label,
                    enable_elastic=True,
                    enable_scale_crop=True,
                    enable_cutout=True,
                    enable_basic=True
                )
            else:
                # Basic augmentations only (flips, rotations, intensity)
                image, label = self._basic_augment(image, label)

        return {
            'image': image,
            'label': label,
            'case': self.cases[idx],
            'slice': self.slices[idx]
        }

    def _basic_augment(
        self, image: torch.Tensor, label: torch.Tensor
    ) -> tuple:
        """Basic augmentations: flips, rotations, intensity."""
        if random.random() > 0.5:
            image = torch.flip(image, dims=[2])
            label = torch.flip(label, dims=[1])
        if random.random() > 0.5:
            image = torch.flip(image, dims=[1])
            label = torch.flip(label, dims=[0])
        k = random.randint(0, 3)
        if k > 0:
            image = torch.rot90(image, k, dims=[1, 2])
            label = torch.rot90(label, k, dims=[0, 1])
        if random.random() > 0.5:
            scale = 0.9 + 0.2 * random.random()
            shift = (random.random() - 0.5) * 0.2
            image = image * scale + shift
        if random.random() > 0.5:
            noise = torch.randn_like(image) * random.uniform(0.02, 0.08)
            image = image + noise
        return image, label
