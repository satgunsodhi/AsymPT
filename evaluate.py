"""
AsymPT: Evaluation Script

Comprehensive evaluation of trained AsymPT models.

Features:
- Per-class and mean Dice scores
- Hausdorff Distance 95 (HD95)
- Visualization of predictions
- Cross-dataset evaluation support

Usage:
    python evaluate.py --checkpoint outputs/best_model.pth --data_dir /path/to/synapse
"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.cuda.amp import autocast
from tqdm import tqdm
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import AsymPT
from datasets import SynapseDataset, CachedSynapseDataset
from utils import (
    SegmentationMetrics,
    visualize_segmentation,
    save_predictions_batch
)


def get_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate AsymPT')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to dataset directory')
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'val', 'test'],
                        help='Dataset split to evaluate')
    parser.add_argument('--output_dir', type=str, default='./eval_results',
                        help='Output directory for results')
    parser.add_argument('--num_classes', type=int, default=9,
                        help='Number of segmentation classes')
    parser.add_argument('--save_predictions', action='store_true',
                        help='Save prediction visualizations')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for evaluation')
    
    # TTA arguments
    parser.add_argument('--tta', action='store_true', default=False,
                        help='Enable Test-Time Augmentation')
    parser.add_argument('--tta_multiscale', action='store_true', default=False,
                        help='Enable multi-scale TTA (adds 0.75x and 1.25x)')
    parser.add_argument('--use_ema', action='store_true', default=True,
                        help='Use EMA weights from checkpoint if available')
    
    return parser.parse_args()


class Evaluator:
    """
    Model evaluator for comprehensive assessment.
    """
    
    # Synapse class names (TransUNet 8-organ standard benchmark)
    CLASS_NAMES = [
        'Background', 'Aorta', 'Gallbladder', 'L.Kidney',
        'R.Kidney', 'Liver', 'Pancreas', 'Spleen', 'Stomach'
    ]
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Setup output directory
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize model
        self._load_model()
        
        # Initialize dataset
        self._init_dataset()
        
        # Initialize metrics
        self.metrics = SegmentationMetrics(
            num_classes=args.num_classes,
            class_names=self.CLASS_NAMES[:args.num_classes],
            include_background=False
        )
    
    def _load_model(self):
        """Load trained model from checkpoint, preferring EMA weights."""
        print(f"\nLoading model from {self.args.checkpoint}...")
        
        # Load checkpoint
        checkpoint = torch.load(self.args.checkpoint, map_location=self.device)
        
        # Get model config from checkpoint
        if 'args' in checkpoint:
            model_args = checkpoint['args']
            num_classes = model_args.get('num_classes', self.args.num_classes)
        else:
            num_classes = self.args.num_classes
        
        # Initialize model
        self.model = AsymPT(
            num_classes=num_classes,
            pretrained=False,
            use_deep_supervision=False
        )
        
        # Load weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Apply EMA weights if available and requested
        if self.args.use_ema and 'ema_state_dict' in checkpoint:
            print("  Loading EMA shadow weights for evaluation...")
            ema_state = checkpoint['ema_state_dict']
            shadow_params = ema_state.get('shadow_params', {})
            for name, param in self.model.named_parameters():
                if name in shadow_params:
                    param.data.copy_(shadow_params[name])
            print(f"  Applied EMA weights ({len(shadow_params)} parameters)")
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"  Model loaded successfully")
        if 'epoch' in checkpoint:
            print(f"  Trained for {checkpoint['epoch'] + 1} epochs")
        if 'best_dice' in checkpoint:
            print(f"  Best validation Dice: {checkpoint['best_dice']:.4f}")
        if self.args.tta:
            print(f"  TTA enabled (multi-flip" + (
                " + multi-scale)" if self.args.tta_multiscale else ")"))
    
    def _init_dataset(self):
        """Initialize evaluation dataset."""
        print(f"\nLoading {self.args.split} dataset from {self.args.data_dir}...")
        
        self.dataset = SynapseDataset(
            data_dir=self.args.data_dir,
            split=self.args.split,
            img_size=224,
            normalize=True,
            augment=False
        )
        
        self.dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        print(f"  Loaded {len(self.dataset)} samples")
    
    @torch.no_grad()
    def evaluate(self) -> dict:
        """Run evaluation and compute metrics."""
        print("\nRunning evaluation...")
        
        self.metrics.reset()
        predictions_dir = self.output_dir / 'predictions'
        
        if self.args.save_predictions:
            predictions_dir.mkdir(exist_ok=True)
        
        all_results = []
        
        for batch_idx, batch in enumerate(tqdm(self.dataloader)):
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            names = batch['name']
            
            # Forward pass with optional TTA
            if self.args.tta:
                pred = self._tta_predict(images)
            else:
                with autocast():
                    outputs = self.model(images)
                pred = torch.argmax(outputs['seg'], dim=1)
            
            # Update metrics
            self.metrics.update(pred, labels)
            
            # Compute per-sample metrics
            for i in range(images.size(0)):
                sample_metrics = self._compute_sample_metrics(
                    pred[i].cpu().numpy(),
                    labels[i].cpu().numpy()
                )
                sample_metrics['name'] = names[i]
                all_results.append(sample_metrics)
            
            # Save predictions
            if self.args.save_predictions:
                save_predictions_batch(
                    images.cpu(),
                    pred.cpu(),
                    labels.cpu(),
                    str(predictions_dir),
                    batch_idx,
                    self.CLASS_NAMES[:self.args.num_classes]
                )
        
        # Compute overall metrics
        overall_metrics = self.metrics.compute()
        
        # Save detailed results
        self._save_results(all_results, overall_metrics)
        
        return overall_metrics
    
    def _compute_sample_metrics(
        self,
        pred: np.ndarray,
        target: np.ndarray
    ) -> dict:
        """Compute metrics for a single sample."""
        from utils.metrics import compute_dice_coefficient, compute_hausdorff_95
        
        metrics = {}
        
        for c in range(1, self.args.num_classes):  # Skip background
            pred_c = (pred == c)
            target_c = (target == c)
            
            dice = compute_dice_coefficient(pred_c, target_c)
            metrics[f'dice_class{c}'] = dice
            
            if np.any(pred_c) or np.any(target_c):
                try:
                    hd95 = compute_hausdorff_95(pred_c, target_c)
                    metrics[f'hd95_class{c}'] = hd95 if not np.isinf(hd95) else np.nan
                except:
                    metrics[f'hd95_class{c}'] = np.nan
            else:
                metrics[f'hd95_class{c}'] = np.nan
        
        return metrics
    
    def _save_results(self, sample_results: list, overall_metrics: dict):
        """Save evaluation results."""
        # Save per-sample results
        df = pd.DataFrame(sample_results)
        df.to_csv(self.output_dir / 'per_sample_results.csv', index=False)
        
        # Save overall metrics
        with open(self.output_dir / 'overall_metrics.txt', 'w') as f:
            f.write("AsymPT Evaluation Results\n")
            f.write("="*50 + "\n\n")
            
            f.write(f"Dataset: {self.args.data_dir}\n")
            f.write(f"Split: {self.args.split}\n")
            f.write(f"Checkpoint: {self.args.checkpoint}\n")
            f.write(f"Number of samples: {overall_metrics.get('num_samples', len(self.dataset))}\n\n")
            
            f.write("Overall Metrics:\n")
            f.write("-"*30 + "\n")
            f.write(f"Mean Dice: {overall_metrics.get('mean_dice', 0):.4f}\n")
            f.write(f"Mean HD95: {overall_metrics.get('mean_hd95', 0):.2f} mm\n\n")
            
            f.write("Per-Class Metrics:\n")
            f.write("-"*30 + "\n")
            
            for c in range(1, self.args.num_classes):
                class_name = self.CLASS_NAMES[c]
                dice_key = f'dice_{class_name}'
                hd95_key = f'hd95_{class_name}'
                
                dice = overall_metrics.get(dice_key, 0)
                hd95 = overall_metrics.get(hd95_key, 0)
                
                f.write(f"{class_name:12s}: Dice={dice:.4f}, HD95={hd95:.2f}\n")
        
        print(f"\nResults saved to {self.output_dir}")
    
    def print_results(self, metrics: dict):
        """Print evaluation results to console."""
        print("\n" + "="*60)
        print("Evaluation Results")
        print("="*60)
        
        print(f"\nOverall Performance:")
        print(f"  Mean Dice: {metrics.get('mean_dice', 0):.4f}")
        print(f"  Mean HD95: {metrics.get('mean_hd95', 0):.2f} mm")
        
        print(f"\nPer-Class Performance:")
        print("-"*45)
        print(f"{'Class':<12} {'Dice':>10} {'HD95 (mm)':>12}")
        print("-"*45)
        
        for c in range(1, self.args.num_classes):
            class_name = self.CLASS_NAMES[c]
            dice_key = f'dice_{class_name}'
            hd95_key = f'hd95_{class_name}'
            
            dice = metrics.get(dice_key, 0)
            hd95 = metrics.get(hd95_key, 0)
            
            print(f"{class_name:<12} {dice:>10.4f} {hd95:>12.2f}")
        
        print("-"*45)
    
    def _tta_predict(self, images: torch.Tensor) -> torch.Tensor:
        """
        Test-Time Augmentation: average softmax probabilities across
        multiple augmented views of the input.
        
        Augmentations:
        - Original
        - Horizontal flip
        - Vertical flip
        - Both flips (180° rotation)
        - Optional: multi-scale (0.75x, 1.0x, 1.25x)
        
        For multi-scale: we scale the image, then resize back to 224×224
        (model's native resolution) before inference, so the model sees
        the content at different effective scales while maintaining
        compatible spatial dimensions for Swin window partitioning.
        
        Args:
            images: [B, C, H, W] input batch
            
        Returns:
            pred: [B, H, W] argmax predictions from averaged probabilities
        """
        import torch.nn.functional as F
        
        B, C, H, W = images.shape
        MODEL_SIZE = 224  # Model's native resolution
        
        # Define flip transforms
        flip_transforms = [
            None,          # Original
            [3],           # Horizontal flip (W dim)
            [2],           # Vertical flip (H dim)
            [2, 3],        # Both flips
        ]
        
        # Define scales
        scales = [1.0]
        if self.args.tta_multiscale:
            scales = [0.75, 1.0, 1.25]
        
        # Accumulate softmax probabilities at original resolution
        prob_sum = torch.zeros(B, self.args.num_classes, H, W, device=images.device)
        n_views = 0
        
        for scale in scales:
            if scale != 1.0:
                # Scale then resize back to model's native resolution
                # This makes the model see content at different effective scales
                scaled_h = int(H * scale)
                scaled_w = int(W * scale)
                # Scale up/down, then resize to 224×224
                scaled_images = F.interpolate(
                    images, size=(scaled_h, scaled_w),
                    mode='bilinear', align_corners=False
                )
                scaled_images = F.interpolate(
                    scaled_images, size=(MODEL_SIZE, MODEL_SIZE),
                    mode='bilinear', align_corners=False
                )
            else:
                # At scale 1.0, just ensure we're at model resolution
                if H != MODEL_SIZE or W != MODEL_SIZE:
                    scaled_images = F.interpolate(
                        images, size=(MODEL_SIZE, MODEL_SIZE),
                        mode='bilinear', align_corners=False
                    )
                else:
                    scaled_images = images
            
            for flip_dims in flip_transforms:
                # Apply flip
                if flip_dims is not None:
                    x = torch.flip(scaled_images, dims=flip_dims)
                else:
                    x = scaled_images
                
                # Forward pass (always at 224×224)
                with autocast():
                    outputs = self.model(x)
                logits = outputs['seg']
                
                # Inverse flip
                if flip_dims is not None:
                    logits = torch.flip(logits, dims=flip_dims)
                
                # Resize logits to original resolution if needed
                if logits.shape[2:] != (H, W):
                    logits = F.interpolate(
                        logits, size=(H, W),
                        mode='bilinear', align_corners=False
                    )
                
                # Accumulate softmax probabilities
                prob_sum += torch.softmax(logits, dim=1)
                n_views += 1
        
        # Average and argmax
        avg_prob = prob_sum / n_views
        pred = torch.argmax(avg_prob, dim=1)
        
        return pred


def main():
    args = get_args()
    
    print("\n" + "="*60)
    print("AsymPT Evaluation")
    print("="*60)
    
    # Create evaluator
    evaluator = Evaluator(args)
    
    # Run evaluation
    metrics = evaluator.evaluate()
    
    # Print results
    evaluator.print_results(metrics)


if __name__ == '__main__':
    main()
