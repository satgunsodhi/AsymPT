"""
AsymPT: Training Script

Complete training pipeline for AsymPT on Synapse Multi-Organ dataset.

Usage:
    python train.py --config configs/config.yaml
    python train.py --data_dir /path/to/synapse --epochs 100 --batch_size 8
"""

import os
import sys
import argparse
import yaml
import time
import random
from datetime import datetime
from pathlib import Path

import copy
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from asympt.models import AsymPT, count_parameters
from asympt.datasets import CachedSynapseDataset
from asympt.datasets.slice_dataset import pick_val_cases, case_to_indices
from asympt.utils import (
    CombinedLoss,
    DeepSupervisionLoss,
    compute_boundary_warmup_scale,
    SegmentationMetrics,
    AverageMeter,
    EMAModel,
    plot_training_curves,
    save_predictions_batch
)
from asympt.utils.eval3d import collect_slices, stack_cases, score


def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # benchmark=True enables cuDNN autotuner for ~15-30% faster convolutions
    # deterministic=False allows faster non-deterministic algorithms
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def _explicit_options(parser: argparse.ArgumentParser, args_list=None) -> set:
    """Destinations of the options actually present on the command line."""
    probe = copy.deepcopy(parser)
    for action in probe._actions:
        action.default = argparse.SUPPRESS
        action.required = False
    return set(vars(probe.parse_args(args=args_list)))


def get_args(args_list: list = None, **kwargs) -> argparse.Namespace:
    """
    Parse command line arguments, load YAML config, and apply keyword overrides.
    
    Args:
        args_list: Optional list of CLI argument strings (e.g. ['--epochs', '200'])
        **kwargs: Direct parameter overrides (e.g. epochs=200, lr=1e-4)
    """
    parser = argparse.ArgumentParser(description='Train AsymPT')
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, default='./data/synapse',
                        help='Dataset directory (train_npz/ or train/ inside it, or the slice files themselves)')
    parser.add_argument('--val_cases', type=int, default=3,
                        help='Without a val/ folder: number of training cases held out for validation')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config YAML file')
    parser.add_argument('--img_size', type=int, default=224,
                        help='Input image resolution')
    
    # Model arguments
    parser.add_argument('--num_classes', type=int, default=9,
                        help='Number of segmentation classes')
    parser.add_argument('--pretrained', action=argparse.BooleanOptionalAction, default=True,
                        help='Use ImageNet-pretrained encoder (--no-pretrained to disable)')
    parser.add_argument('--swin_num_blocks', type=int, default=6,
                        help='Number of Swin Transformer blocks in bottleneck')
    parser.add_argument('--hybrid_out_channels', type=int, default=128,
                        help='Channels of the parallel hybrid block')
    parser.add_argument('--bottleneck_channels', type=int, default=256,
                        help='Channels of the Swin bottleneck')
    parser.add_argument('--decoder_channels', type=int, nargs=4, default=[256, 128, 64, 32],
                        help='Decoder channel progression (4 values)')
    parser.add_argument('--dropout_rate', type=float, default=0.1,
                        help='Dropout2d rate on hybrid and bottleneck features')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=350,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=12,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=3e-4,
                        help='Base learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--encoder_lr_scale', type=float, default=0.1,
                        help='Learning rate scale for encoder')
    
    # Loss arguments
    parser.add_argument('--dice_weight', type=float, default=1.5,
                        help='Dice loss weight')
    parser.add_argument('--ce_weight', type=float, default=1.0,
                        help='Cross-entropy loss weight')
    parser.add_argument('--focal_weight', type=float, default=0.3,
                        help='Focal loss weight (0 to disable)')
    parser.add_argument('--boundary_weight', type=float, default=0.5,
                        help='Boundary distance-transform loss weight (0 to disable)')
    parser.add_argument('--boundary_warmup_start', type=int, default=10,
                        help='Epoch to begin boundary loss warmup')
    parser.add_argument('--boundary_warmup_end', type=int, default=60,
                        help='Epoch when boundary loss reaches full weight')
    parser.add_argument('--label_smoothing', type=float, default=0.05,
                        help='Label smoothing for CE loss')
    parser.add_argument('--deep_supervision', action=argparse.BooleanOptionalAction, default=True,
                        help='Use deep supervision (--no-deep_supervision to disable)')
    parser.add_argument('--class_weight_min', type=float, default=0.7,
                        help='Minimum clamp for class frequency weights')
    parser.add_argument('--class_weight_max', type=float, default=2.0,
                        help='Maximum clamp for class frequency weights')
    
    # Training settings
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True,
                        help='Use automatic mixed precision on CUDA (--no-amp to disable)')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Gradient clipping norm')
    
    # EMA arguments
    parser.add_argument('--ema_decay', type=float, default=0.999,
                        help='EMA decay rate')
    parser.add_argument('--ema_warmup', type=int, default=200,
                        help='EMA warmup steps (linear ramp)')
    
    # Augmentation arguments
    parser.add_argument('--advanced_augmentation', action=argparse.BooleanOptionalAction, default=True,
                        help='Use advanced augmentation: elastic, scale-crop, cutout '
                             '(--no-advanced_augmentation to disable)')
    
    # LR scheduler arguments
    parser.add_argument('--scheduler', type=str, default='cosine',
                        choices=['cosine', 'cosine_warm_restarts'],
                        help='LR scheduler type (cosine or cosine_warm_restarts)')
    parser.add_argument('--lr_eta_min', type=float, default=1e-5,
                        help='Minimum learning rate floor for cosine scheduler')
    parser.add_argument('--lr_T0', type=int, default=30,
                        help='CosineAnnealingWarmRestarts T_0 (initial restart period)')
    parser.add_argument('--lr_Tmult', type=int, default=2,
                        help='CosineAnnealingWarmRestarts T_mult')
    parser.add_argument('--warmup_epochs', type=int, default=15,
                        help='Linear warmup epochs')
    
    # Checkpointing
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='Output directory')
    parser.add_argument('--save_freq', type=int, default=25,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    
    # Early stopping
    parser.add_argument('--patience', type=int, default=50,
                        help='Early stopping patience')
    
    args = parser.parse_args(args=args_list)
    
    # Override config path if provided in kwargs
    if 'config' in kwargs and kwargs['config'] is not None:
        args.config = kwargs['config']
    
    # Load config file if provided
    if args.config is not None and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f) or {}
        
        # Apply YAML values; options given explicitly on the command line keep
        # precedence even when their value equals the default
        explicit = _explicit_options(parser, args_list)
        for key, value in config.items():
            if key not in explicit:
                setattr(args, key, value)
    
    # Apply direct programmatic keyword overrides
    for key, value in kwargs.items():
        setattr(args, key, value)
    
    return args


class Trainer:
    """
    AsymPT Trainer class.
    
    Handles:
    - Model training with mixed precision
    - Validation and metrics computation
    - Checkpointing and early stopping
    - TensorBoard logging
    """
    
    def __init__(self, args=None, **kwargs):
        """
        Initialize Trainer.
        
        Args:
            args: Optional argparse.Namespace, dict, or None (loads defaults).
            **kwargs: Direct hyperparameter overrides (e.g. epochs=200, lr=1e-4).
        """
        if args is None:
            args = get_args(args_list=[], **kwargs)
        elif isinstance(args, dict):
            base_args = get_args(args_list=[])
            for k, v in args.items():
                setattr(base_args, k, v)
            for k, v in kwargs.items():
                setattr(base_args, k, v)
            args = base_args
        elif isinstance(args, argparse.Namespace):
            for k, v in kwargs.items():
                setattr(args, k, v)
        
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Set seed
        set_seed(args.seed)
        
        # Setup output directory
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.output_dir = Path(args.output_dir) / f'run_{timestamp}'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save config
        with open(self.output_dir / 'config.yaml', 'w') as f:
            yaml.dump(vars(args), f)
        
        # Initialize components
        self._init_data()
        self._init_model()
        self._init_ema()
        self._init_optimizer()
        self._init_loss()
        self._init_metrics()
        self._init_logging()
        
        # Training state
        self.start_epoch = 0
        self.best_dice = 0.0
        self.patience_counter = 0
        
        # Load checkpoint if resuming
        if args.resume:
            self._load_checkpoint(args.resume)
    
    def _init_data(self):
        """Initialize data loaders with RAM-cached dataset.

        Training slices come from data_dir/train_npz, data_dir/train or
        data_dir itself (first that exists). Validation uses data_dir/val when
        it exists; otherwise `val_cases` training volumes are held out with the
        same draw as AsymPT_Workflow.ipynb (`pick_val_cases`, seed = args.seed).
        Validation never falls back to the training slices or the test set.
        """
        print(f"\nInitializing data from {self.args.data_dir}...")

        train_dir = next((d for d in (os.path.join(self.args.data_dir, 'train_npz'),
                                      os.path.join(self.args.data_dir, 'train'))
                          if os.path.isdir(d)), self.args.data_dir)
        val_dir = os.path.join(self.args.data_dir, 'val')

        # CachedSynapseDataset keeps every slice in RAM (3-5x faster loading)
        full_train = CachedSynapseDataset(
            data_dir=train_dir,
            img_size=self.args.img_size,
            augment=True,
            use_advanced_augmentation=self.args.advanced_augmentation
        )

        if os.path.isdir(val_dir):
            self.train_dataset = full_train
            self.train_indices = list(range(len(full_train)))
            self.val_dataset = CachedSynapseDataset(
                data_dir=val_dir,
                img_size=self.args.img_size,
                augment=False
            )
            print(f"  Validation: {val_dir}")
        else:
            plain = copy.copy(full_train)          # shares the cached tensors
            plain.augment = False
            val_cases, seed_used, _, _ = pick_val_cases(plain, n=self.args.val_cases, seed=self.args.seed)
            c2i = case_to_indices(plain)
            self.train_indices = [i for c in sorted(c2i) if c not in val_cases for i in c2i[c]]
            val_indices = [i for c in val_cases for i in c2i[c]]
            self.train_dataset = Subset(full_train, self.train_indices)
            self.val_dataset = Subset(plain, val_indices)
            self.val_case_ids = list(val_cases)
            print(f"  No val/ folder: holding out training cases {val_cases} (seed {seed_used})")
        self._train_labels = [full_train.labels[i] for i in self.train_indices]

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.args.batch_size,
            shuffle=True,
            num_workers=self.args.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=self.args.num_workers > 0
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=self.args.num_workers,
            pin_memory=True,
            persistent_workers=self.args.num_workers > 0
        )
        
        print(f"  Train samples: {len(self.train_dataset)} (RAM-cached)")
        print(f"  Val samples: {len(self.val_dataset)} (RAM-cached)")
    
    def _init_model(self):
        """Initialize model."""
        print("\nInitializing AsymPT...")
        
        self.model = AsymPT(
            num_classes=self.args.num_classes,
            pretrained=self.args.pretrained,
            hybrid_out_channels=self.args.hybrid_out_channels,
            bottleneck_channels=self.args.bottleneck_channels,
            decoder_channels=list(self.args.decoder_channels),
            use_deep_supervision=self.args.deep_supervision,
            dropout_rate=self.args.dropout_rate,
            img_size=self.args.img_size,
            swin_num_blocks=self.args.swin_num_blocks
        )
        
        self.model = self.model.to(self.device)
        
        # Print parameter count
        params = count_parameters(self.model)
        print(f"  Total parameters: {params['total']:,}")
        print(f"  Trainable parameters: {params['trainable']:,}")
        print(f"  Encoder parameters: {params.get('encoder', 0):,}")
        print(f"  Hybrid block parameters: {params.get('hybrid_block', 0):,}")
    
    def _init_ema(self):
        """Initialize Exponential Moving Average for model parameters."""
        print(f"\nInitializing EMA (decay={self.args.ema_decay}, warmup={self.args.ema_warmup} steps)...")
        self.ema = EMAModel(
            model=self.model,
            decay=self.args.ema_decay,
            warmup_steps=self.args.ema_warmup
        )
    
    def _init_optimizer(self):
        """Initialize optimizer and scheduler with warm restarts."""
        # Get parameter groups with different learning rates
        param_groups = self.model.get_parameter_groups(
            base_lr=self.args.lr,
            encoder_lr_scale=self.args.encoder_lr_scale
        )
        
        self.optimizer = optim.AdamW(
            param_groups,
            weight_decay=self.args.weight_decay
        )
        
        # LR Scheduler: linear warmup -> single-cycle CosineAnnealingLR (default)
        scheduler_type = getattr(self.args, 'scheduler', 'cosine')
        eta_min = getattr(self.args, 'lr_eta_min', 1e-5)
        
        if scheduler_type == 'cosine':
            main_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=max(1, self.args.epochs - self.args.warmup_epochs),
                eta_min=eta_min
            )
        else:
            main_scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=self.args.lr_T0,
                T_mult=self.args.lr_Tmult,
                eta_min=eta_min
            )
        
        # Linear warmup for the first N epochs
        warmup_scheduler = optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=self.args.warmup_epochs
        )
        
        self.scheduler = optim.lr_scheduler.SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[self.args.warmup_epochs]
        )
        
        # Mixed precision (CUDA only)
        self.use_amp = bool(self.args.amp and self.device.type == 'cuda')
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None
    
    def _init_loss(self):
        """Initialize loss function with focal loss, label smoothing, and class weights."""
        # Compute class frequency weights from training data
        class_weights = self._compute_class_weights()
        
        base_loss = CombinedLoss(
            num_classes=self.args.num_classes,
            dice_weight=self.args.dice_weight,
            ce_weight=self.args.ce_weight,
            focal_weight=self.args.focal_weight,
            boundary_weight=self.args.boundary_weight,
            label_smoothing=self.args.label_smoothing,
            class_weights=class_weights
        )
        
        if self.args.deep_supervision:
            self.criterion = DeepSupervisionLoss(
                base_loss=base_loss,
                weights=[1.0, 0.4, 0.2]
            )
        else:
            self.criterion = base_loss
    
    def _compute_class_weights(self):
        """
        Compute square-root inverse-frequency class weights from the training dataset.
        
        Upweights rare classes (small organs like Gallbladder, Pancreas) without heavily
        penalizing dominant organ volumes (Liver, Spleen). Clamped to [min, max].
        """
        print("  Computing class frequency weights from training data...")
        
        num_classes = self.args.num_classes
        class_counts = torch.zeros(num_classes, dtype=torch.float64)
        
        for label in self._train_labels:   # training slices only (no held-out cases)
            class_counts += torch.bincount(label.flatten(), minlength=num_classes)[:num_classes].double()
        
        total_pixels = class_counts.sum()
        class_freq = class_counts / total_pixels
        
        # Square-root inverse frequency weighting
        weights = torch.ones(num_classes, dtype=torch.float32)
        for c in range(num_classes):
            if class_freq[c] > 0:
                weights[c] = float(torch.sqrt(1.0 / (class_freq[c] * num_classes + 1e-6)))
        
        # Normalize so mean weight = 1.0
        weights = weights / weights.mean()
        
        # Soft clamp to preserve large organs while boosting small organs
        weights = weights.clamp(min=self.args.class_weight_min, max=self.args.class_weight_max)
        
        print(f"    Class weights: {[f'{w:.2f}' for w in weights.tolist()]}")
        
        return weights.to(self.device)
    
    def _init_metrics(self):
        """Initialize metrics."""
        # Training: cheap slice-level Dice only (HD95 per step is too slow).
        # Validation: per-case 3D score from utils.eval3d (see validate()).
        self.train_metrics = SegmentationMetrics(
            num_classes=self.args.num_classes,
            include_background=False,
            compute_hd95=False
        )
    
    def _init_logging(self):
        """Initialize TensorBoard logging."""
        self.writer = SummaryWriter(self.output_dir / 'tensorboard')
        
        # History for plotting
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_dice': [],
            'val_dice': []
        }
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint (includes EMA state)."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'ema_state_dict': self.ema.state_dict(),
            'scaler_state_dict': self.scaler.state_dict() if self.scaler is not None else None,
            'best_dice': float(self.best_dice),
            'patience_counter': self.patience_counter,
            'history': self.history,
            'args': vars(self.args)
        }
        
        # Save latest
        torch.save(checkpoint, self.output_dir / 'latest.pth')
        
        # Save best
        if is_best:
            torch.save(checkpoint, self.output_dir / 'best_model.pth')
        
        # Save periodic
        if (epoch + 1) % self.args.save_freq == 0:
            torch.save(checkpoint, self.output_dir / f'checkpoint_epoch{epoch+1}.pth')
    
    def _load_checkpoint(self, path: str):
        """Load checkpoint (including EMA state)."""
        print(f"\nLoading checkpoint from {path}...")
        
        # Own checkpoint (contains history / args), so the full pickle is needed
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if self.scaler is not None and checkpoint.get('scaler_state_dict'):
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        self.patience_counter = checkpoint.get('patience_counter', 0)
        
        if 'ema_state_dict' in checkpoint:
            self.ema.load_state_dict(checkpoint['ema_state_dict'])
            print("  Restored EMA state")
        
        self.start_epoch = checkpoint['epoch'] + 1
        self.best_dice = checkpoint['best_dice']
        self.history = checkpoint.get('history', self.history)
        
        print(f"  Resumed from epoch {self.start_epoch}, best held-out Dice: {self.best_dice:.2f}")
    
    def train_epoch(self, epoch: int) -> dict:
        """Train for one epoch."""
        self.model.train()
        self.train_metrics.reset()
        
        # Update boundary loss warmup schedule each epoch
        if getattr(self.args, 'boundary_weight', 0) > 0:
            bdy_scale = compute_boundary_warmup_scale(
                epoch + 1,
                self.args.boundary_warmup_start,
                self.args.boundary_warmup_end
            )
            if hasattr(self.criterion, 'base_loss'):
                self.criterion.base_loss.set_boundary_scale(bdy_scale)
            elif hasattr(self.criterion, 'set_boundary_scale'):
                self.criterion.set_boundary_scale(bdy_scale)
        
        loss_meter = AverageMeter('loss')
        dice_meter = AverageMeter('dice')
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.args.epochs} [Train]')
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            
            self.optimizer.zero_grad()

            # Forward pass with mixed precision
            with torch.amp.autocast('cuda', enabled=self.use_amp):
                outputs = self.model(images)
                
                if self.args.deep_supervision:
                    losses = self.criterion(outputs, labels)
                else:
                    losses = self.criterion(outputs['seg'], labels)
                
                loss = losses['total']
            
            # Backward pass
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.args.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.args.grad_clip
                    )
                
                scale_before = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                # The scaler skips the step (and lowers the scale) on inf/NaN grads
                stepped = self.scaler.get_scale() >= scale_before
            else:
                stepped = True
                loss.backward()
                
                if self.args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.args.grad_clip
                    )
                
                self.optimizer.step()
            
            # Update EMA after each optimizer step that actually ran
            if stepped:
                self.ema.update()
            
            # Update metrics
            with torch.no_grad():
                pred = torch.argmax(outputs['seg'], dim=1)
                self.train_metrics.update(pred, labels)
            
            loss_meter.update(loss.item(), images.size(0))
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss_meter.avg:.4f}',
            })
        
        # Compute epoch metrics
        metrics = self.train_metrics.compute()
        metrics['loss'] = loss_meter.avg
        
        return metrics
    
    @torch.no_grad()
    def validate(self, epoch: int) -> dict:
        """Validate with EMA shadow weights: single-pass model(x), per-case 3D
        Dice (%) / HD95 (vox) from utils.eval3d.score on the validation volumes."""
        # Swap to EMA weights for validation
        self.ema.apply_shadow()
        self.model.eval()

        loss_meter = AverageMeter('loss')
        pred_sl, gt_sl = defaultdict(list), defaultdict(list)

        pbar = tqdm(self.val_loader, desc=f'Epoch {epoch+1}/{self.args.epochs} [Val]')

        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)

            # Forward pass
            with torch.amp.autocast('cuda', enabled=self.use_amp):
                outputs = self.model(images)

                if self.args.deep_supervision:
                    losses = self.criterion(outputs, labels)
                else:
                    losses = self.criterion(outputs['seg'], labels)

                loss = losses['total']

            pred = torch.argmax(outputs['seg'], dim=1)
            collect_slices(pred_sl, gt_sl, batch, pred)

            loss_meter.update(loss.item(), images.size(0))
            
            # Save some predictions for visualization
            if batch_idx == 0:
                save_predictions_batch(
                    images[:4].cpu(),
                    pred[:4].cpu(),
                    labels[:4].cpu(),
                    str(self.output_dir / 'predictions'),
                    epoch
                )
        
        # Restore training weights after validation
        self.ema.restore()

        res = score(*stack_cases(pred_sl, gt_sl))
        return {'dice': res['dice'], 'dice_std': res['dice_std'],
                'hd95': res['hd95'], 'hd95_std': res['hd95_std'],
                'loss': loss_meter.avg}
    
    def train(self):
        """Full training loop."""
        print("\n" + "="*60)
        print("Starting training...")
        print("="*60)
        
        for epoch in range(self.start_epoch, self.args.epochs):
            start_time = time.time()
            
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate(epoch)
            
            # Update scheduler
            self.scheduler.step()
            
            # Log metrics
            epoch_time = time.time() - start_time
            # Both in %: train = slice-level Dice (augmented batches, monitoring only),
            # val = per-case 3D Dice on the validation volumes (used for selection)
            train_dice = float(train_metrics.get('mean_dice', 0.0)) * 100.0
            val_dice = float(val_metrics['dice'])

            print(f"\nEpoch {epoch+1}/{self.args.epochs} ({epoch_time:.1f}s)")
            print(f"  Train - Loss: {train_metrics['loss']:.4f}, slice Dice: {train_dice:.2f}%")
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, 3D Dice: {val_dice:.2f} ± "
                  f"{val_metrics['dice_std']:.2f}%, HD95: {val_metrics['hd95']:.2f} (vox)")
            
            # TensorBoard logging
            self.writer.add_scalar('Loss/train', train_metrics['loss'], epoch)
            self.writer.add_scalar('Loss/val', val_metrics['loss'], epoch)
            self.writer.add_scalar('Dice/train', train_dice, epoch)
            self.writer.add_scalar('Dice/val', val_dice, epoch)
            self.writer.add_scalar('HD95_vox/val', val_metrics['hd95'], epoch)
            self.writer.add_scalar('LR', self.optimizer.param_groups[0]['lr'], epoch)
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_dice'].append(train_dice)
            self.history['val_dice'].append(val_dice)
            
            # Check for best model
            is_best = val_dice > self.best_dice
            if is_best:
                self.best_dice = val_dice
                self.patience_counter = 0
                print(f"  New best model! Held-out 3D Dice: {val_dice:.2f}%")
            else:
                self.patience_counter += 1
            
            # Save checkpoint
            self._save_checkpoint(epoch, is_best)
            
            # Early stopping
            if self.patience_counter >= self.args.patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break
        
        # Save final training curves
        plot_training_curves(
            self.history['train_loss'],
            self.history['val_loss'],
            self.history['train_dice'],
            self.history['val_dice'],
            save_path=str(self.output_dir / 'training_curves.png'),
            show=False
        )
        
        print("\n" + "="*60)
        print(f"Training complete!")
        print(f"Best held-out 3D Dice: {self.best_dice:.2f}%")
        print(f"Results saved to: {self.output_dir}")
        print("="*60)
        
        self.writer.close()


def main(args=None, **kwargs):
    if args is None:
        args = get_args(**kwargs)
    elif isinstance(args, dict):
        base_args = get_args(args_list=[])
        for k, v in args.items():
            setattr(base_args, k, v)
        for k, v in kwargs.items():
            setattr(base_args, k, v)
        args = base_args
    elif isinstance(args, argparse.Namespace):
        for k, v in kwargs.items():
            setattr(args, k, v)
    
    print("\n" + "="*60)
    print("AsymPT: Asymmetric Parallel Transformer for Medical Image Segmentation")
    print("="*60)
    
    # Print device info
    if torch.cuda.is_available():
        print(f"\nUsing GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("\nUsing CPU (training will be slow)")
    
    # Create trainer and start training
    trainer = Trainer(args)
    trainer.train()


if __name__ == '__main__':
    main()
