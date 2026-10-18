"""
AsymPT: Advanced Data Augmentation

Augmentation strategies specifically designed for medical image segmentation:
- Elastic deformation (simulates soft tissue motion)
- Random scale + crop (multi-scale robustness)
- Cutout / random erasing (forces contextual learning)
- Spatial augmentation pipeline

These augmentations target the overfitting gap observed in training
(train Dice ~0.96 vs val Dice ~0.88).
"""

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import random
import math
from typing import Tuple, Optional


def elastic_deformation(
    image: torch.Tensor,
    label: torch.Tensor,
    alpha: float = 50.0,
    sigma: float = 5.0,
    p: float = 0.3
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply elastic deformation to image and label.
    
    Simulates soft tissue deformation common in abdominal CT.
    Uses a smooth random displacement field.
    
    Args:
        image: [C, H, W] tensor
        label: [H, W] tensor (integer class labels)
        alpha: Deformation magnitude
        sigma: Gaussian smoothing sigma for displacement field
        p: Probability of applying
        
    Returns:
        Deformed (image, label) pair
    """
    if random.random() > p:
        return image, label
    
    _, h, w = image.shape
    
    # Create random displacement field at lower resolution for efficiency
    grid_size = max(h // 8, 4)
    
    # Random displacements
    dx = torch.randn(1, 1, grid_size, grid_size, device=image.device) * (alpha / h)
    dy = torch.randn(1, 1, grid_size, grid_size, device=image.device) * (alpha / w)
    
    # Smooth by upsampling (acts as Gaussian smoothing)
    dx = F.interpolate(dx, size=(h, w), mode='bilinear', align_corners=False)
    dy = F.interpolate(dy, size=(h, w), mode='bilinear', align_corners=False)
    
    # Create sampling grid
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(-1, 1, h, device=image.device),
        torch.linspace(-1, 1, w, device=image.device),
        indexing='ij'
    )
    
    grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)  # [1, H, W, 2]
    grid = grid + torch.stack([dx.squeeze(), dy.squeeze()], dim=-1).unsqueeze(0)
    
    # Apply to image (bilinear)
    image_deformed = F.grid_sample(
        image.unsqueeze(0), grid, mode='bilinear', 
        padding_mode='border', align_corners=False
    ).squeeze(0)
    
    # Apply to label (nearest neighbor to preserve class indices)
    label_deformed = F.grid_sample(
        label.unsqueeze(0).unsqueeze(0).float(), grid, mode='nearest',
        padding_mode='border', align_corners=False
    ).squeeze(0).squeeze(0).long()
    
    return image_deformed, label_deformed


def random_scale_crop(
    image: torch.Tensor,
    label: torch.Tensor,
    scale_range: Tuple[float, float] = (0.8, 1.2),
    p: float = 0.5
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Randomly scale the image/label then crop back to original size.
    
    Provides multi-scale robustness — important for organs of varying sizes.
    
    Args:
        image: [C, H, W] tensor
        label: [H, W] tensor
        scale_range: (min_scale, max_scale)
        p: Probability of applying
        
    Returns:
        Scaled and cropped (image, label) pair
    """
    if random.random() > p:
        return image, label
    
    _, h, w = image.shape
    scale = random.uniform(*scale_range)
    
    new_h = int(h * scale)
    new_w = int(w * scale)
    
    # Resize
    image_scaled = F.interpolate(
        image.unsqueeze(0), size=(new_h, new_w),
        mode='bilinear', align_corners=False
    ).squeeze(0)
    
    label_scaled = F.interpolate(
        label.unsqueeze(0).unsqueeze(0).float(), size=(new_h, new_w),
        mode='nearest'
    ).squeeze(0).squeeze(0).long()
    
    # Crop or pad back to original size
    if scale >= 1.0:
        # Random crop
        top = random.randint(0, new_h - h)
        left = random.randint(0, new_w - w)
        image_out = image_scaled[:, top:top+h, left:left+w]
        label_out = label_scaled[top:top+h, left:left+w]
    else:
        # Pad with zeros (background)
        pad_h = h - new_h
        pad_w = w - new_w
        pad_top = pad_h // 2
        pad_left = pad_w // 2
        
        image_out = F.pad(image_scaled, 
                         (pad_left, pad_w - pad_left, pad_top, pad_h - pad_top),
                         mode='constant', value=0)
        label_out = F.pad(label_scaled,
                         (pad_left, pad_w - pad_left, pad_top, pad_h - pad_top),
                         mode='constant', value=0)
    
    return image_out, label_out


def cutout(
    image: torch.Tensor,
    label: torch.Tensor,
    num_holes: int = 1,
    hole_size_range: Tuple[float, float] = (0.05, 0.15),
    p: float = 0.3
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply cutout (random erasing) to image only.
    
    Forces the model to learn from partial context and reduces
    over-reliance on specific spatial locations.
    
    Args:
        image: [C, H, W] tensor
        label: [H, W] tensor (unchanged)
        num_holes: Number of rectangular holes to cut
        hole_size_range: Range of hole size as fraction of image size
        p: Probability of applying
        
    Returns:
        (image_with_cutout, label) pair — label is NOT modified
    """
    if random.random() > p:
        return image, label
    
    _, h, w = image.shape
    image_out = image.clone()
    
    for _ in range(num_holes):
        hole_frac = random.uniform(*hole_size_range)
        hole_h = int(h * hole_frac)
        hole_w = int(w * hole_frac)
        
        top = random.randint(0, h - hole_h)
        left = random.randint(0, w - hole_w)
        
        image_out[:, top:top+hole_h, left:left+hole_w] = 0.0
    
    return image_out, label


def apply_augmentation_pipeline(
    image: torch.Tensor,
    label: torch.Tensor,
    enable_elastic: bool = True,
    enable_scale_crop: bool = True,
    enable_cutout: bool = True,
    enable_basic: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply the full augmentation pipeline.
    
    Order: spatial augs → intensity augs → cutout
    
    Args:
        image: [C, H, W] tensor
        label: [H, W] tensor
        enable_*: Toggle individual augmentation types
        
    Returns:
        Augmented (image, label) pair
    """
    # === Spatial Augmentations ===
    
    # Elastic deformation
    if enable_elastic:
        image, label = elastic_deformation(image, label, alpha=50.0, sigma=5.0, p=0.3)
    
    # Random scale + crop
    if enable_scale_crop:
        image, label = random_scale_crop(image, label, scale_range=(0.8, 1.2), p=0.5)
    
    if enable_basic:
        # Horizontal flip
        if random.random() > 0.5:
            image = torch.flip(image, dims=[2])
            label = torch.flip(label, dims=[1])
        
        # Vertical flip
        if random.random() > 0.5:
            image = torch.flip(image, dims=[1])
            label = torch.flip(label, dims=[0])
        
        # Random rotation (90° increments)
        k = random.randint(0, 3)
        if k > 0:
            image = torch.rot90(image, k, dims=[1, 2])
            label = torch.rot90(label, k, dims=[0, 1])
    
    # === Intensity Augmentations (image only) ===
    if enable_basic:
        # Brightness/contrast
        if random.random() > 0.5:
            scale = 0.9 + 0.2 * random.random()
            shift = (random.random() - 0.5) * 0.2
            image = image * scale + shift
        
        # Gaussian noise
        if random.random() > 0.5:
            noise = torch.randn_like(image) * random.uniform(0.02, 0.08)
            image = image + noise
        
        # Gaussian blur
        if random.random() > 0.3:
            sigma = random.uniform(0.5, 1.5)
            image = TF.gaussian_blur(image, kernel_size=5, sigma=sigma)
    
    # === Cutout (last, only affects image) ===
    if enable_cutout:
        image, label = cutout(image, label, num_holes=1, 
                            hole_size_range=(0.05, 0.15), p=0.3)
    
    return image, label
