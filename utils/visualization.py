"""
AsymPT: Visualization Utilities

Tools for visualizing:
- Attention maps from hybrid block
- Segmentation predictions
- Training progress
- Feature activations
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
from typing import Dict, List, Optional, Tuple, Union
import os


# Define colormap for Synapse classes (TransUNet 8-organ standard benchmark)
SYNAPSE_COLORS = [
    [0, 0, 0],          # 0: Background - Black
    [255, 0, 0],        # 1: Aorta - Red
    [0, 255, 0],        # 2: Gallbladder - Green
    [0, 0, 255],        # 3: Left Kidney - Blue
    [255, 255, 0],      # 4: Right Kidney - Yellow
    [255, 0, 255],      # 5: Liver - Magenta
    [0, 255, 255],      # 6: Pancreas - Cyan
    [255, 128, 0],      # 7: Spleen - Orange
    [128, 0, 255],      # 8: Stomach - Purple
]


def get_colormap(num_classes: int = 9) -> ListedColormap:
    """Get colormap for segmentation visualization."""
    colors = np.array(SYNAPSE_COLORS[:num_classes]) / 255.0
    return ListedColormap(colors)


def visualize_segmentation(
    image: torch.Tensor,
    pred: torch.Tensor,
    target: Optional[torch.Tensor] = None,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    show: bool = True
) -> Optional[Figure]:
    """
    Visualize segmentation prediction.
    
    Args:
        image: Input image [C, H, W] or [H, W]
        pred: Predicted segmentation [H, W] or logits [C, H, W]
        target: Ground truth segmentation [H, W] (optional)
        class_names: Names of classes for legend
        save_path: Path to save figure
        show: Whether to display figure
        
    Returns:
        matplotlib Figure if show=False
    """
    # Convert to numpy
    image_np: np.ndarray
    pred_np: np.ndarray
    target_np: Optional[np.ndarray] = None
    
    if isinstance(image, torch.Tensor):
        image_np = image.cpu().numpy()
    else:
        image_np = image
    
    if isinstance(pred, torch.Tensor):
        if pred.dim() == 3:
            pred = torch.argmax(pred, dim=0)
        pred_np = pred.cpu().numpy()
    else:
        pred_np = pred
    
    if target is not None:
        if isinstance(target, torch.Tensor):
            target_np = target.cpu().numpy()
        else:
            target_np = target
    
    # Handle channel dimension
    if image_np.ndim == 3:
        if image_np.shape[0] in [1, 3]:
            image_np = image_np[0] if image_np.shape[0] == 1 else np.transpose(image_np, (1, 2, 0))
    
    # Normalize image for display
    image_np = (image_np - image_np.min()) / (image_np.max() - image_np.min() + 1e-8)
    
    # Create figure
    num_cols = 3 if target_np is not None else 2
    fig, axes = plt.subplots(1, num_cols, figsize=(5 * num_cols, 5))
    
    cmap = get_colormap(int(pred_np.max()) + 1)
    
    # Plot image
    axes[0].imshow(image_np, cmap='gray' if image_np.ndim == 2 else None)
    axes[0].set_title('Input Image')
    axes[0].axis('off')
    
    # Plot prediction
    axes[1].imshow(pred_np, cmap=cmap, vmin=0, vmax=len(SYNAPSE_COLORS) - 1)
    axes[1].set_title('Prediction')
    axes[1].axis('off')
    
    # Plot ground truth
    if target_np is not None:
        axes[2].imshow(target_np, cmap=cmap, vmin=0, vmax=len(SYNAPSE_COLORS) - 1)
        axes[2].set_title('Ground Truth')
        axes[2].axis('off')
    
    # Add legend
    if class_names is not None:
        handles = [Rectangle((0, 0), 1, 1, fc=np.array(SYNAPSE_COLORS[i])/255) 
                   for i in range(len(class_names))]
        fig.legend(handles, class_names, loc='lower center', ncol=min(5, len(class_names)))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
        return None
    else:
        return fig


def visualize_attention_maps(
    image: torch.Tensor,
    cnn_feat: torch.Tensor,
    trans_feat: torch.Tensor,
    fused_feat: torch.Tensor,
    save_path: Optional[str] = None,
    show: bool = True
) -> Optional[Figure]:
    """
    Visualize attention/feature maps from hybrid block.
    
    Args:
        image: Input image [C, H, W]
        cnn_feat: CNN branch features [C, H, W]
        trans_feat: Transformer branch features [C, H, W]
        fused_feat: Fused features [C, H, W]
        save_path: Path to save figure
        show: Whether to display figure
    """
    # Convert to numpy and reduce channel dimension
    def reduce_features(feat):
        if isinstance(feat, torch.Tensor):
            feat = feat.cpu().numpy()
        if feat.ndim == 3:
            # Mean across channels
            feat = np.mean(feat, axis=0)
        return (feat - feat.min()) / (feat.max() - feat.min() + 1e-8)
    
    # Prepare image
    image_np: np.ndarray
    if isinstance(image, torch.Tensor):
        image_np = image.cpu().numpy()
    else:
        image_np = image
    if image_np.ndim == 3:
        image_np = image_np[0] if image_np.shape[0] == 1 else np.mean(image_np, axis=0)
    image_np = (image_np - image_np.min()) / (image_np.max() - image_np.min() + 1e-8)
    
    cnn_map = reduce_features(cnn_feat)
    trans_map = reduce_features(trans_feat)
    fused_map = reduce_features(fused_feat)
    
    # Create figure
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    axes[0].imshow(image_np, cmap='gray')
    axes[0].set_title('Input Image')
    axes[0].axis('off')
    
    axes[1].imshow(cnn_map, cmap='hot')
    axes[1].set_title('CNN Features (Local)')
    axes[1].axis('off')
    
    axes[2].imshow(trans_map, cmap='hot')
    axes[2].set_title('Transformer Features (Global)')
    axes[2].axis('off')
    
    axes[3].imshow(fused_map, cmap='hot')
    axes[3].set_title('Fused Features')
    axes[3].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
        return None
    else:
        return fig


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    train_dice: List[float],
    val_dice: List[float],
    save_path: Optional[str] = None,
    show: bool = True
) -> Optional[Figure]:
    """
    Plot training curves.
    
    Args:
        train_losses: Training loss per epoch
        val_losses: Validation loss per epoch
        train_dice: Training Dice per epoch
        val_dice: Validation Dice per epoch
        save_path: Path to save figure
        show: Whether to display figure
    """
    epochs = range(1, len(train_losses) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss plot
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss')
    ax1.plot(epochs, val_losses, 'r-', label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Dice plot
    ax2.plot(epochs, train_dice, 'b-', label='Train Dice')
    ax2.plot(epochs, val_dice, 'r-', label='Val Dice')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Dice Score')
    ax2.set_title('Training and Validation Dice')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
        return None
    else:
        return fig


def save_predictions_batch(
    images: torch.Tensor,
    preds: torch.Tensor,
    targets: torch.Tensor,
    output_dir: str,
    batch_idx: int,
    class_names: Optional[List[str]] = None
):
    """
    Save batch of predictions as images.
    
    Args:
        images: Batch of images [B, C, H, W]
        preds: Batch of predictions [B, H, W]
        targets: Batch of targets [B, H, W]
        output_dir: Directory to save images
        batch_idx: Batch index for naming
        class_names: Class names for legend
    """
    os.makedirs(output_dir, exist_ok=True)
    
    batch_size = images.shape[0]
    
    for i in range(batch_size):
        save_path = os.path.join(output_dir, f'batch{batch_idx:04d}_sample{i:02d}.png')
        
        fig = visualize_segmentation(
            image=images[i],
            pred=preds[i],
            target=targets[i],
            class_names=class_names,
            save_path=save_path,
            show=False
        )
        
        if fig is not None:
            plt.close(fig)


def compute_sample_dice(pred_np: np.ndarray, target_np: np.ndarray, num_classes: int = 9) -> Tuple[float, Dict[str, float]]:
    """
    Compute per-class and mean Dice for a single sample.
    
    Args:
        pred_np: Predicted labels [H, W]
        target_np: Ground truth labels [H, W]
        num_classes: Number of classes
        
    Returns:
        (mean_dice, {class_idx: dice_score})
    """
    class_dice = {}
    dice_vals = []
    
    for c in range(1, num_classes):  # Skip background
        pred_c = (pred_np == c)
        target_c = (target_np == c)
        
        if not np.any(pred_c) and not np.any(target_c):
            continue  # Skip classes not present in either
        
        intersection = np.sum(pred_c & target_c)
        cardinality = np.sum(pred_c) + np.sum(target_c)
        
        if cardinality == 0:
            dice = 1.0
        else:
            dice = 2.0 * intersection / cardinality
        
        class_dice[c] = dice
        dice_vals.append(dice)
    
    mean_dice = np.mean(dice_vals) if dice_vals else 0.0
    return mean_dice, class_dice


def visualize_predictions_grid(
    images: torch.Tensor,
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_samples: int = 6,
    class_names: Optional[List[str]] = None,
    num_classes: int = 9,
    save_path: Optional[str] = None,
    show: bool = True
) -> Optional[Figure]:
    """
    Visualize predictions in a grid with curated sample selection.
    
    Selects the most informative slices (those with the most organs present)
    and shows per-slice Dice scores alongside input, GT, and prediction.
    
    Args:
        images: Batch of images [B, C, H, W]
        preds: Predicted labels [B, H, W] (integer class indices)
        targets: Ground truth labels [B, H, W]
        num_samples: Number of samples to display
        class_names: Names for each class
        num_classes: Total number of classes
        save_path: Path to save figure
        show: Whether to display figure
        
    Returns:
        matplotlib Figure if show=False
    """
    if class_names is None:
        class_names = ['BG', 'Aorta', 'Gallbl', 'L.Kid', 'R.Kid',
                       'Liver', 'Pancreas', 'Spleen', 'Stomach']
    
    # Convert to numpy
    if isinstance(images, torch.Tensor):
        images_np = images.cpu().numpy()
    else:
        images_np = images
    if isinstance(preds, torch.Tensor):
        preds_np = preds.cpu().numpy()
    else:
        preds_np = preds
    if isinstance(targets, torch.Tensor):
        targets_np = targets.cpu().numpy()
    else:
        targets_np = targets
    
    batch_size = images_np.shape[0]
    
    # Score each sample by number of unique foreground classes present
    sample_scores = []
    for i in range(batch_size):
        gt_classes = set(np.unique(targets_np[i])) - {0}  # Exclude background
        num_organs = len(gt_classes)
        fg_pixels = np.sum(targets_np[i] > 0)
        # Composite score: prioritize samples with many organs and substantial foreground
        score = num_organs * 1000 + fg_pixels
        sample_scores.append((score, i))
    
    # Sort by score (descending) and pick top samples
    sample_scores.sort(key=lambda x: x[0], reverse=True)
    selected = [idx for _, idx in sample_scores[:num_samples]]
    
    if len(selected) == 0:
        print("No samples with foreground found!")
        return None
    
    num_show = min(num_samples, len(selected))
    
    cmap = get_colormap(num_classes)
    
    fig, axes = plt.subplots(num_show, 4, figsize=(20, 4.5 * num_show))
    if num_show == 1:
        axes = axes[np.newaxis, :]
    
    for row, idx in enumerate(selected[:num_show]):
        # Get image (first channel for grayscale)
        img = images_np[idx]
        if img.ndim == 3:
            img = img[0] if img.shape[0] == 1 else np.mean(img, axis=0)
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        
        gt = targets_np[idx]
        pred = preds_np[idx]
        
        # Compute per-slice Dice
        mean_dice, per_class_dice = compute_sample_dice(pred, gt, num_classes)
        
        # Col 0: Input image
        axes[row, 0].imshow(img, cmap='gray')
        organs_present = [class_names[c] for c in sorted(set(np.unique(gt)) - {0})]
        axes[row, 0].set_title(f'Input (organs: {", ".join(organs_present)})', fontsize=9)
        axes[row, 0].axis('off')
        
        # Col 1: Ground truth
        axes[row, 1].imshow(gt, cmap=cmap, vmin=0, vmax=num_classes - 1, interpolation='nearest')
        axes[row, 1].set_title('Ground Truth', fontsize=10)
        axes[row, 1].axis('off')
        
        # Col 2: Prediction
        axes[row, 2].imshow(pred, cmap=cmap, vmin=0, vmax=num_classes - 1, interpolation='nearest')
        dice_str = f'Prediction (mDice: {mean_dice:.3f})'
        axes[row, 2].set_title(dice_str, fontsize=10, 
                               color='green' if mean_dice > 0.8 else 'orange' if mean_dice > 0.6 else 'red')
        axes[row, 2].axis('off')
        
        # Col 3: Error overlay — show where prediction differs from GT
        axes[row, 3].imshow(img, cmap='gray', alpha=0.7)
        # Create error mask: Green = correct foreground, Red = errors
        error_map = np.zeros((*gt.shape, 4), dtype=np.float32)
        correct_fg = (pred == gt) & (gt > 0)
        wrong = (pred != gt)
        false_positive = wrong & (pred > 0) & (gt == 0)
        false_negative = wrong & (pred == 0) & (gt > 0)
        misclass = wrong & (pred > 0) & (gt > 0)
        
        error_map[correct_fg] = [0, 1, 0, 0.4]      # Green: correct
        error_map[false_positive] = [1, 1, 0, 0.6]   # Yellow: false positive
        error_map[false_negative] = [1, 0, 0, 0.6]   # Red: false negative
        error_map[misclass] = [1, 0.5, 0, 0.6]       # Orange: misclassified
        
        axes[row, 3].imshow(error_map)
        axes[row, 3].set_title('Errors (🟢correct 🔴FN 🟡FP 🟠misclass)', fontsize=9)
        axes[row, 3].axis('off')
    
    # Add legend for organ colors
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=np.array(SYNAPSE_COLORS[i])/255, 
                            label=class_names[i]) 
                       for i in range(1, num_classes)]
    fig.legend(handles=legend_elements, loc='lower center', 
              ncol=min(8, num_classes-1), fontsize=9,
              bbox_to_anchor=(0.5, -0.02))
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.06)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
        return None
    else:
        return fig


if __name__ == "__main__":
    # Test visualization
    print("Testing visualization utilities...")
    
    # Create dummy data
    image = torch.randn(3, 224, 224)
    pred = torch.randint(0, 9, (224, 224))
    target = torch.randint(0, 9, (224, 224))
    
    class_names = ['BG', 'Aorta', 'Gallbl', 'L.Kid', 'R.Kid', 
                   'Liver', 'Pancreas', 'Spleen', 'Stomach']
    
    # Test segmentation visualization
    print("Testing segmentation visualization...")
    fig = visualize_segmentation(
        image, pred, target,
        class_names=class_names,
        show=False
    )
    print("Segmentation visualization: OK")
    plt.close(fig)
    
    # Test attention visualization
    print("Testing attention visualization...")
    cnn_feat = torch.randn(128, 28, 28)
    trans_feat = torch.randn(128, 28, 28)
    fused_feat = torch.randn(128, 28, 28)
    
    fig = visualize_attention_maps(
        image, cnn_feat, trans_feat, fused_feat,
        show=False
    )
    print("Attention visualization: OK")
    plt.close(fig)
    
    # Test training curves
    print("Testing training curves...")
    epochs = 50
    train_losses = np.random.rand(epochs) * 0.5 + 0.5
    train_losses = np.sort(train_losses)[::-1]
    val_losses = train_losses + np.random.rand(epochs) * 0.1
    train_dice = 1 - train_losses
    val_dice = 1 - val_losses
    
    fig = plot_training_curves(
        train_losses.tolist(),
        val_losses.tolist(),
        train_dice.tolist(),
        val_dice.tolist(),
        show=False
    )
    print("Training curves: OK")
    plt.close(fig)
    
    # Test predictions grid
    print("Testing predictions grid...")
    batch_images = torch.randn(8, 3, 224, 224)
    batch_preds = torch.randint(0, 9, (8, 224, 224))
    batch_targets = torch.randint(0, 9, (8, 224, 224))
    
    fig = visualize_predictions_grid(
        batch_images, batch_preds, batch_targets,
        num_samples=3,
        class_names=class_names,
        show=False
    )
    print("Predictions grid: OK")
    if fig:
        plt.close(fig)
    
    print("\nAll visualization tests passed!")
