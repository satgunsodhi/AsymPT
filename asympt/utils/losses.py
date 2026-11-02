"""
AsymPT: Loss Functions

Combined loss functions for medical image segmentation:
- Dice Loss: Handles class imbalance
- Cross-Entropy Loss: Pixel-wise classification
- Focal Loss: Focus on hard examples
- Boundary Loss: Distance-transform-based boundary awareness
- Deep Supervision Loss: Multi-scale consistency
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, List


_EDT_POOL = None


def _edt_pool():
    """Shared thread pool for distance transforms (SciPy releases the GIL in the EDT)."""
    global _EDT_POOL
    if _EDT_POOL is None:
        import os
        from concurrent.futures import ThreadPoolExecutor
        n = min(8, os.cpu_count() or 1)
        _EDT_POOL = ThreadPoolExecutor(max_workers=n) if n > 1 else False
    return _EDT_POOL or None


class DiceLoss(nn.Module):
    """
    Dice Loss for multi-class segmentation.
    
    Dice coefficient is particularly useful for imbalanced datasets
    common in medical imaging (small organs vs background).
    
    Formula: DiceLoss = 1 - (2 * intersection + smooth) / (sum + smooth)
    
    Args:
        num_classes: Number of segmentation classes
        smooth: Smoothing factor to avoid division by zero
        weight: Optional class weights
    """
    
    def __init__(
        self,
        num_classes: int,
        smooth: float = 1.0,
        weight: Optional[torch.Tensor] = None
    ):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.weight = weight
    
    def forward(
        self, 
        pred: torch.Tensor, 
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Dice loss.
        
        Args:
            pred: Predicted logits [B, C, H, W]
            target: Ground truth labels [B, H, W]
            
        Returns:
            Dice loss value
        """
        # Apply softmax to get probabilities
        pred = F.softmax(pred, dim=1)
        
        # One-hot encode target
        target_one_hot = F.one_hot(target, self.num_classes)  # [B, H, W, C]
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()  # [B, C, H, W]
        
        # Compute Dice for each class
        dims = (0, 2, 3)  # Sum over batch, height, width
        
        intersection = torch.sum(pred * target_one_hot, dim=dims)
        cardinality = torch.sum(pred + target_one_hot, dim=dims)
        
        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        
        # Weighted mean over classes (plain mean without weights); normalising
        # by the weight sum keeps the loss in [0, 1]
        if self.weight is not None:
            w = self.weight.to(device=dice_score.device, dtype=dice_score.dtype)
            mean_dice = (dice_score * w).sum() / w.sum().clamp_min(1e-8)
        else:
            mean_dice = dice_score.mean()

        dice_loss = 1.0 - mean_dice
        
        return dice_loss


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    Down-weights easy examples and focuses training on hard negatives.
    Useful for small organ segmentation.
    
    Reference: Lin et al., "Focal Loss for Dense Object Detection" (2017)
    
    Args:
        alpha: Weighting factor for each class
        gamma: Focusing parameter (higher = more focus on hard examples)
    """
    
    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(
        self, 
        pred: torch.Tensor, 
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Focal loss.
        
        Args:
            pred: Predicted logits [B, C, H, W]
            target: Ground truth labels [B, H, W]
        """
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        
        # Get predicted probability for true class
        pred_prob = F.softmax(pred, dim=1)
        p_t = pred_prob.gather(1, target.unsqueeze(1)).squeeze(1)
        
        # Focal weight
        focal_weight = self.alpha * (1 - p_t) ** self.gamma
        
        focal_loss = focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class BoundaryLoss(nn.Module):
    """
    Boundary Loss for medical image segmentation.
    
    Uses distance transforms from ground truth labels to penalize predictions
    that are far from the true organ boundaries. This is particularly effective
    for improving segmentation of organs with complex contours.
    
    The loss computes a signed distance transform for each class, then uses
    the predicted softmax probabilities to weight these distances. Correct 
    predictions near boundaries contribute low loss, while incorrect predictions
    far from boundaries are heavily penalized.
    
    Reference: Kervadec et al., "Boundary loss for highly unbalanced 
    segmentation" (MIDL 2019)
    
    Args:
        num_classes: Number of segmentation classes
        include_background: Whether to include background in boundary loss
    """
    
    def __init__(
        self,
        num_classes: int,
        include_background: bool = False
    ):
        super().__init__()
        self.num_classes = num_classes
        self.include_background = include_background
    
    @staticmethod
    def _signed_distance(mask):
        """Signed distance map of a boolean mask, normalised to [-1, 1] (None if trivial)."""
        from scipy.ndimage import distance_transform_edt
        import numpy as np
        m = mask.astype(np.float64)
        if m.sum() == 0 or m.sum() == m.size:
            return None
        pos_dist = distance_transform_edt(1 - m)
        neg_dist = distance_transform_edt(m)
        signed_dist = pos_dist - neg_dist          # negative inside, positive outside
        max_val = max(pos_dist.max(), neg_dist.max(), 1e-8)
        return signed_dist / max_val

    @torch.no_grad()
    def _compute_distance_maps(self, target: torch.Tensor) -> torch.Tensor:
        """
        Compute distance transform maps for each class in the target.

        Signed distance per class: negative inside the region, positive outside,
        normalised to [-1, 1]; an absent class is all +1, a full-image class all -1.

        Speed (results unchanged):
          * The last result is reused when called again with the *same* target
            tensor object (DeepSupervisionLoss calls the base loss once per head
            with one target). The cache holds a reference to that tensor, so a
            new batch is always a different object and is recomputed.
          * Classes that `forward` does not use (background when
            include_background=False) are filled with +1 instead of computed.
          * The per-(sample, class) transforms run on a thread pool.

        Args:
            target: Ground truth labels [B, H, W]

        Returns:
            Distance maps [B, C, H, W]
        """
        import numpy as np
        cached = getattr(self, '_dist_cache', None)
        if cached is not None and cached[0] is target and cached[1] == target._version:
            return cached[2]

        B, H, W = target.shape
        target_np = target.cpu().numpy()
        start_class = 0 if self.include_background else 1
        out = np.ones((B, self.num_classes, H, W), dtype=np.float32)
        jobs = [(b, c) for b in range(B) for c in range(start_class, self.num_classes)]

        def _one(job):
            b, c = job
            mask = target_np[b] == c
            if not mask.any():
                return                               # absent: all +1
            if mask.all():
                out[b, c] = -1.0
                return
            out[b, c] = self._signed_distance(mask)

        pool = _edt_pool()
        if pool is None:
            for j in jobs:
                _one(j)
        else:
            list(pool.map(_one, jobs))
        dist_maps = torch.from_numpy(out).to(target.device)
        self._dist_cache = (target, target._version, dist_maps)
        return dist_maps
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute boundary loss.
        
        Args:
            pred: Predicted logits [B, C, H, W]
            target: Ground truth labels [B, H, W]
            
        Returns:
            Boundary loss value
        """
        # Get softmax probabilities
        pred_soft = F.softmax(pred, dim=1)
        
        # Compute distance maps
        dist_maps = self._compute_distance_maps(target)
        
        # Boundary loss: sum of (softmax * signed_distance) per class
        start_class = 0 if self.include_background else 1
        
        boundary_loss = torch.tensor(0.0, device=pred.device)
        num_classes_used = 0
        
        for c in range(start_class, self.num_classes):
            # Multiply predicted probability by signed distance
            # Correct predictions (high prob where distance is negative) → low loss
            # Incorrect predictions (high prob where distance is positive) → high loss
            class_loss = (pred_soft[:, c] * dist_maps[:, c]).mean()
            boundary_loss = boundary_loss + class_loss
            num_classes_used += 1
        
        if num_classes_used > 0:
            boundary_loss = boundary_loss / num_classes_used
        
        return boundary_loss


class CombinedLoss(nn.Module):
    """
    Combined loss for medical image segmentation.
    
    Default: Dice Loss + Cross-Entropy Loss (1:1 ratio)
    
    Args:
        num_classes: Number of segmentation classes
        dice_weight: Weight for Dice loss
        ce_weight: Weight for Cross-Entropy loss
        focal_weight: Weight for Focal loss (0 to disable)
        boundary_weight: Weight for Boundary loss (0 to disable)
        class_weights: Optional per-class weights
        label_smoothing: Label smoothing factor for CE loss
    """
    
    def __init__(
        self,
        num_classes: int,
        dice_weight: float = 1.0,
        ce_weight: float = 1.0,
        focal_weight: float = 0.0,
        boundary_weight: float = 0.0,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0
    ):
        super().__init__()
        
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.focal_weight = focal_weight
        self.boundary_weight = boundary_weight
        
        self.dice_loss = DiceLoss(num_classes, weight=class_weights)
        self.ce_loss = nn.CrossEntropyLoss(
            weight=class_weights, label_smoothing=label_smoothing
        )
        
        if focal_weight > 0:
            self.focal_loss = FocalLoss()
        
        if boundary_weight > 0:
            self.boundary_loss = BoundaryLoss(num_classes)
        
        # For boundary warmup scheduling
        self._boundary_scale = 1.0
    
    def set_boundary_scale(self, scale: float):
        """Set the boundary loss scale factor (used for warmup scheduling)."""
        self._boundary_scale = max(0.0, min(1.0, scale))
    
    def forward(
        self, 
        pred: torch.Tensor, 
        target: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.
        
        Args:
            pred: Predicted logits [B, C, H, W]
            target: Ground truth labels [B, H, W]
            
        Returns:
            Dictionary with total loss and individual components
        """
        losses = {}
        total = 0.0
        
        if self.dice_weight > 0:
            dice = self.dice_loss(pred, target)
            losses['dice'] = dice
            total = total + self.dice_weight * dice
        
        if self.ce_weight > 0:
            ce = self.ce_loss(pred, target)
            losses['ce'] = ce
            total = total + self.ce_weight * ce
        
        if self.focal_weight > 0:
            focal = self.focal_loss(pred, target)
            losses['focal'] = focal
            total = total + self.focal_weight * focal
        
        if self.boundary_weight > 0 and self._boundary_scale > 0:
            boundary = self.boundary_loss(pred, target)
            losses['boundary'] = boundary
            total = total + self.boundary_weight * self._boundary_scale * boundary
        
        losses['total'] = total
        
        return losses


class DeepSupervisionLoss(nn.Module):
    """
    Deep Supervision Loss for multi-scale consistency.
    
    Applies loss at multiple decoder levels to improve gradient flow
    and encourage consistent predictions across scales.
    
    Args:
        base_loss: Base loss function to apply
        weights: Weights for each output level [main, ds1, ds2, ...]
    """
    
    def __init__(
        self,
        base_loss: nn.Module,
        weights: List[float] = [1.0, 0.4, 0.2]
    ):
        super().__init__()
        self.base_loss = base_loss
        self.weights = weights
    
    def forward(
        self, 
        outputs: Dict[str, torch.Tensor], 
        target: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute deep supervision loss.
        
        Args:
            outputs: Dictionary with 'seg', 'ds1', 'ds2' etc.
            target: Ground truth labels [B, H, W]
            
        Returns:
            Dictionary with total loss and components
        """
        losses = {}
        total = 0.0
        
        # Main segmentation output
        main_loss = self.base_loss(outputs['seg'], target)
        if isinstance(main_loss, dict):
            losses.update({f'main_{k}': v for k, v in main_loss.items()})
            main_total = main_loss['total']
        else:
            losses['main'] = main_loss
            main_total = main_loss
        
        total = total + self.weights[0] * main_total
        
        # Deep supervision outputs
        for i, (key, weight) in enumerate(zip(['ds1', 'ds2'], self.weights[1:]), 1):
            if key in outputs and outputs[key] is not None:
                ds_loss = self.base_loss(outputs[key], target)
                if isinstance(ds_loss, dict):
                    losses[f'ds{i}'] = ds_loss['total']
                    total = total + weight * ds_loss['total']
                else:
                    losses[f'ds{i}'] = ds_loss
                    total = total + weight * ds_loss
        
        losses['total'] = total
        
        return losses


def compute_boundary_warmup_scale(epoch: int, warmup_start: int = 0, warmup_end: int = 50) -> float:
    """
    Compute linear warmup scale for boundary loss.
    
    Args:
        epoch: Current training epoch (1-indexed)
        warmup_start: Epoch to start boundary loss (before this, scale=0)
        warmup_end: Epoch by which boundary loss reaches full weight
        
    Returns:
        Scale factor in [0.0, 1.0]
    """
    if epoch < warmup_start:
        return 0.0
    elif epoch >= warmup_end:
        return 1.0
    else:
        return (epoch - warmup_start) / max(warmup_end - warmup_start, 1)


if __name__ == "__main__":
    # Test loss functions
    print("Testing loss functions...")
    
    # Create dummy data
    batch_size = 2
    num_classes = 9
    height, width = 224, 224
    
    pred = torch.randn(batch_size, num_classes, height, width)
    target = torch.randint(0, num_classes, (batch_size, height, width))
    
    # Test Dice Loss
    dice_loss = DiceLoss(num_classes)
    dice = dice_loss(pred, target)
    print(f"Dice Loss: {dice.item():.4f}")
    
    # Test Boundary Loss
    boundary_loss = BoundaryLoss(num_classes)
    boundary = boundary_loss(pred, target)
    print(f"Boundary Loss: {boundary.item():.4f}")
    
    # Test Combined Loss (with boundary)
    combined_loss = CombinedLoss(num_classes, boundary_weight=0.5)
    combined = combined_loss(pred, target)
    print(f"Combined Loss: {combined['total'].item():.4f}")
    print(f"  Dice: {combined['dice'].item():.4f}")
    print(f"  CE: {combined['ce'].item():.4f}")
    print(f"  Boundary: {combined['boundary'].item():.4f}")
    
    # Test warmup schedule
    for ep in [0, 10, 25, 50, 100]:
        scale = compute_boundary_warmup_scale(ep, warmup_start=10, warmup_end=60)
        print(f"  Epoch {ep}: boundary_scale={scale:.3f}")
    
    # Test Deep Supervision Loss
    outputs = {
        'seg': pred,
        'ds1': pred,
        'ds2': pred
    }
    
    ds_loss = DeepSupervisionLoss(CombinedLoss(num_classes))
    ds = ds_loss(outputs, target)
    print(f"\nDeep Supervision Loss: {ds['total'].item():.4f}")
