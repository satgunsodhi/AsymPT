"""
AsymPT: Exponential Moving Average (EMA) Model

Maintains an exponential moving average of model parameters during training.
Using EMA weights for evaluation typically gives +0.5-1% Dice improvement
by reducing noise in the learned parameters.

Usage:
    model = AsymPT(...)
    ema = EMAModel(model, decay=0.999)
    
    for epoch in range(num_epochs):
        train_one_epoch(model, ...)
        ema.update()  # Update EMA weights
        
        # For validation, use EMA model
        ema.apply_shadow()  # Load EMA weights into model
        validate(model, ...)
        ema.restore()  # Restore training weights
"""

import torch
import torch.nn as nn
from typing import Optional
from copy import deepcopy


class EMAModel:
    """
    Exponential Moving Average of model parameters.
    
    Maintains shadow parameters: θ_ema = decay * θ_ema + (1 - decay) * θ_model
    
    Args:
        model: The model whose parameters to track
        decay: EMA decay rate (higher = smoother, 0.999 is typical)
        warmup_steps: Number of steps before EMA starts (uses copy until then)
    """
    
    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        warmup_steps: int = 0
    ):
        self.model = model
        self.decay = decay
        self.warmup_steps = warmup_steps
        self.step_count = 0
        
        # Store shadow (EMA) parameters
        self.shadow_params = {}
        # Store backup of original parameters (for restore)
        self.backup_params = {}
        
        # Initialize shadow as copy of current model
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow_params[name] = param.data.clone()
    
    def get_decay(self) -> float:
        """Get current decay rate (ramps up during warmup)."""
        if self.step_count < self.warmup_steps:
            # Linear ramp from 0 to decay
            return self.decay * (self.step_count / self.warmup_steps)
        return self.decay
    
    @torch.no_grad()
    def update(self, model: Optional[nn.Module] = None):
        """
        Update EMA parameters.
        Call this after each optimizer step.
        """
        if model is not None:
            self.model = model
        decay = self.get_decay()
        self.step_count += 1
        
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow_params:
                self.shadow_params[name].mul_(decay).add_(
                    param.data, alpha=1.0 - decay
                )
    
    def apply_shadow(self, model: Optional[nn.Module] = None):
        """
        Load EMA parameters into model (for evaluation).
        Backs up current parameters so they can be restored.
        """
        target_model = model if model is not None else self.model
        self.backup_params = {}
        for name, param in target_model.named_parameters():
            if param.requires_grad and name in self.shadow_params:
                self.backup_params[name] = param.data.clone()
                param.data.copy_(self.shadow_params[name])
    
    def restore(self, model: Optional[nn.Module] = None):
        """
        Restore original (training) parameters after evaluation.
        """
        target_model = model if model is not None else self.model
        for name, param in target_model.named_parameters():
            if param.requires_grad and name in self.backup_params:
                param.data.copy_(self.backup_params[name])
        self.backup_params = {}
    
    def state_dict(self):
        """Get EMA state for checkpointing."""
        return {
            'shadow_params': self.shadow_params,
            'step_count': self.step_count,
            'decay': self.decay,
        }
    
    def load_state_dict(self, state_dict):
        """Load EMA state from checkpoint."""
        self.shadow_params = state_dict['shadow_params']
        self.step_count = state_dict['step_count']
        self.decay = state_dict['decay']
