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


# Define colormap for Synapse classes
SYNAPSE_COLORS = [
    [0, 0, 0],          # 0: Background - Black
    [255, 0, 0],        # 1: Spleen - Red
    [0, 255, 0],        # 2: Right Kidney - Green
    [0, 0, 255],        # 3: Left Kidney - Blue
    [255, 255, 0],      # 4: Gallbladder - Yellow
    [255, 0, 255],      # 5: Esophagus - Magenta
    [0, 255, 255],      # 6: Liver - Cyan
    [255, 128, 0],      # 7: Stomach - Orange
    [128, 0, 255],      # 8: Aorta - Purple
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


if __name__ == "__main__":
    # Test visualization
    print("Testing visualization utilities...")
    
    # Create dummy data
    image = torch.randn(3, 224, 224)
    pred = torch.randint(0, 9, (224, 224))
    target = torch.randint(0, 9, (224, 224))
    
    class_names = ['BG', 'Spleen', 'R.Kid', 'L.Kid', 'Gallbl', 
                   'Esoph', 'Liver', 'Stomach', 'Aorta']
    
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
    
    print("\nAll visualization tests passed!")
