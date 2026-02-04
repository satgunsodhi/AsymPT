"""
AFNet-v3: Evaluation Script

Comprehensive evaluation of trained AFNet-v3 models.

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

from models import AFNetV3
from datasets import SynapseDataset
from utils import (
    SegmentationMetrics,
    visualize_segmentation,
    save_predictions_batch
)


def get_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate AFNet-v3')
    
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
    
    return parser.parse_args()


class Evaluator:
    """
    Model evaluator for comprehensive assessment.
    """
    
    # Synapse class names
    CLASS_NAMES = [
        'Background', 'Spleen', 'R.Kidney', 'L.Kidney',
        'Gallbladder', 'Esophagus', 'Liver', 'Stomach', 'Aorta'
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
        """Load trained model from checkpoint."""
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
        self.model = AFNetV3(
            num_classes=num_classes,
            pretrained=False,
            use_deep_supervision=False
        )
        
        # Load weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"  Model loaded successfully")
        if 'epoch' in checkpoint:
            print(f"  Trained for {checkpoint['epoch'] + 1} epochs")
        if 'best_dice' in checkpoint:
            print(f"  Best validation Dice: {checkpoint['best_dice']:.4f}")
    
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
            
            # Forward pass
            with autocast():
                outputs = self.model(images)
            
            # Get predictions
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
            f.write("AFNet-v3 Evaluation Results\n")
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


def main():
    args = get_args()
    
    print("\n" + "="*60)
    print("AFNet-v3 Evaluation")
    print("="*60)
    
    # Create evaluator
    evaluator = Evaluator(args)
    
    # Run evaluation
    metrics = evaluator.evaluate()
    
    # Print results
    evaluator.print_results(metrics)


if __name__ == '__main__':
    main()
