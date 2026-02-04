"""
AsymPT: Evaluation Metrics

Metrics for medical image segmentation evaluation:
- Dice Similarity Coefficient (DSC)
- Hausdorff Distance 95th percentile (HD95)
- Per-class metrics and averaging
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, cast
from scipy.ndimage import distance_transform_edt
import warnings


def compute_dice_coefficient(
    pred: np.ndarray,
    target: np.ndarray,
    smooth: float = 1e-5
) -> float:
    """
    Compute Dice Similarity Coefficient for binary masks.
    
    DSC = 2 * |X ∩ Y| / (|X| + |Y|)
    
    Args:
        pred: Binary prediction mask
        target: Binary ground truth mask
        smooth: Smoothing factor
        
    Returns:
        Dice coefficient [0, 1]
    """
    pred = pred.astype(bool).flatten()
    target = target.astype(bool).flatten()
    
    intersection = np.sum(pred & target)
    cardinality = np.sum(pred) + np.sum(target)
    
    if cardinality == 0:
        return 1.0 if intersection == 0 else 0.0
    
    return (2.0 * intersection + smooth) / (cardinality + smooth)


def compute_hausdorff_95(
    pred: np.ndarray,
    target: np.ndarray
) -> float:
    """
    Compute 95th percentile Hausdorff Distance.
    
    HD95 measures the distance between the predicted and ground truth
    surface boundaries, taking the 95th percentile to be robust to outliers.
    
    Args:
        pred: Binary prediction mask
        target: Binary ground truth mask
        
    Returns:
        HD95 distance (in pixels/voxels)
    """
    pred = pred.astype(bool)
    target = target.astype(bool)
    
    # Handle edge cases
    if not np.any(pred) and not np.any(target):
        return 0.0
    if not np.any(pred) or not np.any(target):
        return np.inf
    
    # Compute surface distances
    pred_dt = cast(np.ndarray, distance_transform_edt(pred))
    target_dt = cast(np.ndarray, distance_transform_edt(target))
    pred_surface = pred ^ (pred_dt <= 1)
    target_surface = target ^ (target_dt <= 1)
    
    # Distance transform from surfaces
    pred_dist = cast(np.ndarray, distance_transform_edt(~pred))
    target_dist = cast(np.ndarray, distance_transform_edt(~target))
    
    # Surface distances
    pred_to_target = target_dist[pred_surface]
    target_to_pred = pred_dist[target_surface]
    
    if len(pred_to_target) == 0 or len(target_to_pred) == 0:
        return np.inf
    
    # 95th percentile
    hd95 = max(
        np.percentile(pred_to_target, 95),
        np.percentile(target_to_pred, 95)
    )
    
    return hd95


class SegmentationMetrics:
    """
    Comprehensive metrics computation for multi-class segmentation.
    
    Computes:
    - Per-class Dice coefficients
    - Mean Dice (mDice)
    - Per-class HD95
    - Mean HD95 (mHD95)
    
    Args:
        num_classes: Number of segmentation classes
        class_names: Optional list of class names for reporting
        include_background: Whether to include background in mean metrics
    """
    
    def __init__(
        self,
        num_classes: int,
        class_names: Optional[List[str]] = None,
        include_background: bool = False
    ):
        self.num_classes = num_classes
        self.include_background = include_background
        
        if class_names is None:
            class_names = [f'class_{i}' for i in range(num_classes)]
        self.class_names = class_names
        
        self.reset()
    
    def reset(self):
        """Reset accumulated metrics."""
        self.dice_scores = {i: [] for i in range(self.num_classes)}
        self.hd95_scores = {i: [] for i in range(self.num_classes)}
        self.sample_count = 0
    
    def update(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ):
        """
        Update metrics with new predictions.
        
        Args:
            pred: Predicted logits [B, C, H, W] or class indices [B, H, W]
            target: Ground truth labels [B, H, W]
        """
        # Convert to numpy
        pred_tensor = pred
        if pred_tensor.dim() == 4:
            pred_tensor = torch.argmax(pred_tensor, dim=1)
        
        pred_np: np.ndarray = pred_tensor.cpu().numpy()
        target_np: np.ndarray = target.cpu().numpy()
        
        batch_size = pred_np.shape[0]
        
        for b in range(batch_size):
            for c in range(self.num_classes):
                pred_c = (pred_np[b] == c)
                target_c = (target_np[b] == c)
                
                # Compute Dice
                dice = compute_dice_coefficient(pred_c, target_c)
                self.dice_scores[c].append(dice)
                
                # Compute HD95 (skip if no GT or pred for this class)
                if np.any(pred_c) or np.any(target_c):
                    try:
                        hd95 = compute_hausdorff_95(pred_c, target_c)
                        if not np.isinf(hd95):
                            self.hd95_scores[c].append(hd95)
                    except Exception as e:
                        warnings.warn(f"HD95 computation failed: {e}")
            
            self.sample_count += 1
    
    def compute(self) -> Dict[str, float]:
        """
        Compute final metrics.
        
        Returns:
            Dictionary with per-class and mean metrics
        """
        metrics = {}
        
        # Per-class Dice
        start_class = 0 if self.include_background else 1
        dice_values = []
        hd95_values = []
        
        for c in range(self.num_classes):
            if len(self.dice_scores[c]) > 0:
                class_dice = np.mean(self.dice_scores[c])
                metrics[f'dice_{self.class_names[c]}'] = class_dice
                
                if c >= start_class:
                    dice_values.append(class_dice)
            
            if len(self.hd95_scores[c]) > 0:
                class_hd95 = np.mean(self.hd95_scores[c])
                metrics[f'hd95_{self.class_names[c]}'] = class_hd95
                
                if c >= start_class:
                    hd95_values.append(class_hd95)
        
        # Mean metrics
        if dice_values:
            metrics['mean_dice'] = np.mean(dice_values)
        
        if hd95_values:
            metrics['mean_hd95'] = np.mean(hd95_values)
        
        metrics['num_samples'] = self.sample_count
        
        return metrics


class AverageMeter:
    """Computes and stores the average and current value."""
    
    def __init__(self, name: str = ''):
        self.name = name
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def compute_confusion_matrix(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int
) -> np.ndarray:
    """
    Compute confusion matrix.
    
    Args:
        pred: Predicted class indices [N]
        target: Ground truth indices [N]
        num_classes: Number of classes
        
    Returns:
        Confusion matrix [num_classes, num_classes]
    """
    pred_np: np.ndarray = pred.cpu().numpy().flatten()
    target_np: np.ndarray = target.cpu().numpy().flatten()
    
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    
    for p, t in zip(pred_np, target_np):
        confusion[int(t), int(p)] += 1
    
    return confusion


if __name__ == "__main__":
    # Test metrics
    print("Testing segmentation metrics...")
    
    num_classes = 9
    
    # Create dummy data
    pred = torch.randint(0, num_classes, (4, 224, 224))
    target = torch.randint(0, num_classes, (4, 224, 224))
    
    # Create metrics calculator
    metrics = SegmentationMetrics(
        num_classes=num_classes,
        class_names=['bg', 'spleen', 'r_kidney', 'l_kidney', 
                     'gallbladder', 'esophagus', 'liver', 'stomach', 'aorta']
    )
    
    # Update with batch
    metrics.update(pred, target)
    
    # Compute results
    results = metrics.compute()
    
    print("\nMetrics:")
    for name, value in results.items():
        if isinstance(value, float):
            print(f"  {name}: {value:.4f}")
        else:
            print(f"  {name}: {value}")
