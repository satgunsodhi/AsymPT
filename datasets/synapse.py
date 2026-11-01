"""
AsymPT: Synapse Multi-Organ Dataset

Dataset loader for the Synapse Multi-Organ Segmentation dataset.
Supports 2D slice extraction from 3D CT volumes with proper preprocessing.

Dataset: 30 cases, 8 organs (aorta, gallbladder, left kidney, right kidney,
         liver, pancreas, spleen, stomach)

Reference: https://www.synapse.org/#!Synapse:syn3193805/wiki/217789
"""

import os
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple, Callable
import random
from scipy.ndimage import zoom, rotate
from scipy.ndimage import gaussian_filter


class SynapseDataset(Dataset):
    """
    Synapse Multi-Organ Segmentation Dataset.
    
    Loads 2D slices from preprocessed h5 files or raw NIfTI volumes.
    Supports data augmentation and normalization.
    
    Args:
        data_dir: Path to dataset directory
        split: 'train', 'val', or 'test'
        transform: Optional transform function
        img_size: Target image size (default: 224)
        normalize: Whether to apply intensity normalization
        augment: Whether to apply data augmentation (only for training)
    """
    
    # Class labels for Synapse dataset (TransUNet 8-organ standard benchmark)
    CLASSES = {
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
    
    NUM_CLASSES = 9  # Default for 8 organs + background
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        transform: Optional[Callable] = None,
        img_size: int = 224,
        normalize: bool = True,
        augment: bool = True
    ):
        super().__init__()
        
        self.data_dir = data_dir
        self.split = split
        self.transform = transform
        self.img_size = img_size
        self.normalize = normalize
        self.augment = augment and (split == 'train')
        
        # Load file list
        self.samples = self._load_file_list()
        
        print(f"Loaded {len(self.samples)} samples for {split} split")
    
    def _load_file_list(self) -> List[Dict]:
        """Load list of samples from dataset directory."""
        samples = []
        
        import re
        # Check for preprocessed h5 files
        h5_dir = os.path.join(self.data_dir, f'{self.split}_npz')
        if os.path.exists(h5_dir):
            for fname in sorted(os.listdir(h5_dir)):
                if fname.endswith('.npz'):
                    name = fname.replace('.npz', '')
                    cid = name.split('_')[0]
                    s_match = re.search(r'slice(\d+)', name)
                    s_idx = int(s_match.group(1)) if s_match else 0
                    samples.append({
                        'type': 'npz',
                        'path': os.path.join(h5_dir, fname),
                        'name': name,
                        'case': cid,
                        'slice': s_idx
                    })
        
        # Alternative: Check for h5 files
        h5_dir = os.path.join(self.data_dir, f'{self.split}_vol_h5')
        if os.path.exists(h5_dir) and len(samples) == 0:
            for fname in sorted(os.listdir(h5_dir)):
                if fname.endswith('.h5'):
                    cid = fname.replace('.npy.h5', '').replace('.h5', '')
                    # Load h5 and extract slices
                    with h5py.File(os.path.join(h5_dir, fname), 'r') as f:
                        num_slices = f['image'].shape[0]
                    
                    for slice_idx in range(num_slices):
                        samples.append({
                            'type': 'h5',
                            'path': os.path.join(h5_dir, fname),
                            'slice_idx': slice_idx,
                            'name': f"{cid}_slice{slice_idx:03d}",
                            'case': cid,
                            'slice': slice_idx
                        })
        
        # If no files found, create dummy samples for testing
        if len(samples) == 0:
            print(f"Warning: No data files found in {self.data_dir}. Creating dummy samples.")
            for i in range(100 if self.split == 'train' else 20):
                samples.append({
                    'type': 'dummy',
                    'name': f'case0001_slice{i:03d}',
                    'case': 'case0001',
                    'slice': i
                })
        
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        if sample['type'] == 'npz':
            data = np.load(sample['path'])
            image = data['image'].astype(np.float32)
            label = data['label'].astype(np.int64)
        elif sample['type'] == 'h5':
            with h5py.File(sample['path'], 'r') as f:
                image = f['image'][sample['slice_idx']].astype(np.float32)
                label = f['label'][sample['slice_idx']].astype(np.int64)
        else:
            # Generate dummy data for testing
            image = np.random.randn(self.img_size, self.img_size).astype(np.float32)
            label = np.random.randint(0, self.NUM_CLASSES, (self.img_size, self.img_size)).astype(np.int64)
        
        # Ensure correct dimensions
        if image.ndim == 2:
            image = image[np.newaxis, ...]  # Add channel dim
        
        # Resize if needed
        if image.shape[-2:] != (self.img_size, self.img_size):
            image, label = self._resize(image, label)
        
        # Normalize intensity
        if self.normalize:
            image = self._normalize(image)
        
        # Data augmentation
        if self.augment:
            image, label = self._augment(image, label)
        
        # Convert to tensor
        image = torch.from_numpy(image.copy()).float()
        label = torch.from_numpy(label.copy()).long()
        
        # Expand to 3 channels if needed (for pretrained encoder)
        if image.shape[0] == 1:
            image = image.repeat(3, 1, 1)
        
        return {
            'image': image,
            'label': label,
            'name': sample['name'],
            'case': sample.get('case', sample['name'].split('_')[0]),
            'slice': sample.get('slice', 0)
        }
    
    def _resize(
        self, 
        image: np.ndarray, 
        label: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Resize image and label to target size."""
        c, h, w = image.shape
        
        # Calculate zoom factors
        zoom_h = self.img_size / h
        zoom_w = self.img_size / w
        
        # Resize image (bilinear interpolation)
        resized_image = zoom(image, (1, zoom_h, zoom_w), order=1).astype(np.float32)
        
        # Resize label (nearest neighbor to preserve classes)
        resized_label = zoom(label, (zoom_h, zoom_w), order=0)
        
        return resized_image, resized_label.astype(np.int64)
    
    def _normalize(self, image: np.ndarray) -> np.ndarray:
        """Normalize image intensity to zero mean and unit variance."""
        # Clip to reasonable CT range (in HU)
        image = np.clip(image, -1000, 1000)
        
        # Z-score normalization
        mean = np.mean(image)
        std = np.std(image) + 1e-8
        
        return ((image - mean) / std).astype(np.float32)
    
    def _augment(
        self, 
        image: np.ndarray, 
        label: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply random data augmentation."""
        
        # Random horizontal flip
        if random.random() > 0.5:
            image = np.flip(image, axis=-1)
            label = np.flip(label, axis=-1)
        
        # Random vertical flip
        if random.random() > 0.5:
            image = np.flip(image, axis=-2)
            label = np.flip(label, axis=-2)
        
        # Random rotation (90 degree increments)
        k = random.randint(0, 3)
        if k > 0:
            image = np.rot90(image, k, axes=(-2, -1))
            label = np.rot90(label, k, axes=(-2, -1))
        
        # Random intensity shift (for image only)
        if random.random() > 0.5:
            shift = random.uniform(-0.1, 0.1)
            image = image + shift
        
        # Random contrast adjustment
        if random.random() > 0.5:
            factor = random.uniform(0.8, 1.2)
            mean = np.mean(image)
            image = (image - mean) * factor + mean
        
        # Random Gaussian noise
        if random.random() > 0.7:
            noise = np.random.normal(0, 0.05, image.shape)
            image = image + noise
        
        return image.copy(), label.copy()


class CachedSynapseDataset(Dataset):
    """
    High-performance Synapse dataset that pre-loads ALL data into RAM.
    
    Eliminates per-sample disk I/O and scipy resize bottleneck.
    Augmentations run as fast PyTorch tensor ops, keeping the GPU fed.
    
    Args:
        data_dir: Path to directory containing .h5 or .npz files
        img_size: Target spatial size (default: 224)
        augment: Whether to apply data augmentation
        use_advanced_augmentation: Use elastic deformation, scale-crop, cutout
    """
    
    NUM_CLASSES = 9
    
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
        
        import re
        if not files:
            print(f"Warning: No data files found in {data_dir}. Creating dummy samples.")
            for i in range(100 if self.augment else 20):
                self.images.append(torch.randn(3, self.img_size, self.img_size))
                self.labels.append(torch.randint(0, self.NUM_CLASSES, (self.img_size, self.img_size)))
                self.cases.append('case0001')
                self.slices.append(i)
            return
        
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
                data = np.load(fpath)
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
                # Use the full augmentation pipeline from utils/augmentation.py
                from utils.augmentation import apply_augmentation_pipeline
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


class SynapseDataModule:
    """
    Data module for managing train/val/test dataloaders.
    
    Provides easy access to dataloaders with proper configuration.
    """
    
    def __init__(
        self,
        data_dir: str,
        batch_size: int = 8,
        num_workers: int = 4,
        img_size: int = 224,
        pin_memory: bool = True
    ):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.img_size = img_size
        self.pin_memory = pin_memory
        
        self._train_dataset = None
        self._val_dataset = None
        self._test_dataset = None
    
    @property
    def train_dataset(self) -> SynapseDataset:
        if self._train_dataset is None:
            self._train_dataset = SynapseDataset(
                self.data_dir, split='train', 
                img_size=self.img_size, augment=True
            )
        return self._train_dataset
    
    @property
    def val_dataset(self) -> SynapseDataset:
        if self._val_dataset is None:
            self._val_dataset = SynapseDataset(
                self.data_dir, split='val',
                img_size=self.img_size, augment=False
            )
        return self._val_dataset
    
    @property
    def test_dataset(self) -> SynapseDataset:
        if self._test_dataset is None:
            self._test_dataset = SynapseDataset(
                self.data_dir, split='test',
                img_size=self.img_size, augment=False
            )
        return self._test_dataset
    
    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=True
        )
    
    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory
        )
    
    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=1,  # Test one at a time for metrics
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory
        )


if __name__ == "__main__":
    # Test dataset loading
    print("Testing SynapseDataset...")
    
    # Create dummy data directory
    data_dir = "./data/synapse"
    
    # Test with dummy data
    dataset = SynapseDataset(data_dir, split='train', img_size=224)
    
    print(f"Dataset length: {len(dataset)}")
    
    # Get sample
    sample = dataset[0]
    
    print(f"Image shape: {sample['image'].shape}")
    print(f"Label shape: {sample['label'].shape}")
    print(f"Image dtype: {sample['image'].dtype}")
    print(f"Label dtype: {sample['label'].dtype}")
    print(f"Label unique values: {torch.unique(sample['label'])}")
    
    # Test dataloader
    print("\nTesting DataLoader...")
    
    data_module = SynapseDataModule(data_dir, batch_size=4)
    train_loader = data_module.train_dataloader()
    
    batch = next(iter(train_loader))
    print(f"Batch image shape: {batch['image'].shape}")
    print(f"Batch label shape: {batch['label'].shape}")
