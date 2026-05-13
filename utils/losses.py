"""
AsymPT: Loss Functions

Combined loss functions for medical image segmentation:
- Dice Loss: Handles class imbalance
- Cross-Entropy Loss: Pixel-wise classification
- Deep Supervision Loss: Multi-scale consistency
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, List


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
        
        # Apply class weights if provided
        if self.weight is not None:
            dice_score = dice_score * self.weight.to(dice_score.device)
        
        # Average over classes (excluding background optionally)
        dice_loss = 1.0 - dice_score.mean()
        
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


class CombinedLoss(nn.Module):
    """
    Combined loss for medical image segmentation.
    
    Default: Dice Loss + Cross-Entropy Loss (1:1 ratio)
    
    Args:
        num_classes: Number of segmentation classes
        dice_weight: Weight for Dice loss
        ce_weight: Weight for Cross-Entropy loss
        focal_weight: Weight for Focal loss (0 to disable)
        class_weights: Optional per-class weights
    """
    
    def __init__(
        self,
        num_classes: int,
        dice_weight: float = 1.0,
        ce_weight: float = 1.0,
        focal_weight: float = 0.0,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0
    ):
        super().__init__()
        
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.focal_weight = focal_weight
        
        self.dice_loss = DiceLoss(num_classes, weight=class_weights)
        self.ce_loss = nn.CrossEntropyLoss(
            weight=class_weights, label_smoothing=label_smoothing
        )
        
        if focal_weight > 0:
            self.focal_loss = FocalLoss()
    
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
    
    # Test Combined Loss
    combined_loss = CombinedLoss(num_classes)
    combined = combined_loss(pred, target)
    print(f"Combined Loss: {combined['total'].item():.4f}")
    print(f"  Dice: {combined['dice'].item():.4f}")
    print(f"  CE: {combined['ce'].item():.4f}")
    
    # Test Deep Supervision Loss
    outputs = {
        'seg': pred,
        'ds1': pred,
        'ds2': pred
    }
    
    ds_loss = DeepSupervisionLoss(CombinedLoss(num_classes))
    ds = ds_loss(outputs, target)
    print(f"\nDeep Supervision Loss: {ds['total'].item():.4f}")
