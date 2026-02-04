"""
AFNet-v3 Utils Package
"""

from .losses import DiceLoss, FocalLoss, CombinedLoss, DeepSupervisionLoss
from .metrics import (
    SegmentationMetrics, 
    AverageMeter,
    compute_dice_coefficient,
    compute_hausdorff_95,
    compute_confusion_matrix
)
from .visualization import (
    visualize_segmentation,
    visualize_attention_maps,
    plot_training_curves,
    save_predictions_batch
)

__all__ = [
    # Losses
    'DiceLoss',
    'FocalLoss', 
    'CombinedLoss',
    'DeepSupervisionLoss',
    # Metrics
    'SegmentationMetrics',
    'AverageMeter',
    'compute_dice_coefficient',
    'compute_hausdorff_95',
    'compute_confusion_matrix',
    # Visualization
    'visualize_segmentation',
    'visualize_attention_maps',
    'plot_training_curves',
    'save_predictions_batch'
]
