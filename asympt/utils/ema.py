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
from typing import Iterator, Optional, Tuple


def ema_tensors(model: nn.Module) -> Iterator[Tuple[str, torch.Tensor]]:
    """(name, tensor) pairs an EMA tracks: trainable parameters and all buffers.

    Buffers (BatchNorm running mean / var / num_batches_tracked) are included so
    that EMA weights are evaluated with matching normalisation statistics.
    """
    for name, p in model.named_parameters():
        if p.requires_grad:
            yield name, p
    for name, b in model.named_buffers():
        yield name, b


class EMAModel:
    """
    Exponential Moving Average of model parameters and BatchNorm buffers.
    
    Maintains shadow tensors: theta_ema = decay * theta_ema + (1 - decay) * theta_model
    for floating-point parameters / buffers; integer buffers are copied.
    
    Args:
        model: The model whose parameters to track
        decay: EMA decay rate (higher = smoother, 0.999 is typical)
        warmup_steps: Number of steps over which the decay ramps up linearly from 0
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
        
        # Shadow (EMA) tensors and a backup of the live ones (for restore)
        self.shadow_params = {name: t.detach().clone() for name, t in ema_tensors(model)}
        self.backup_params = {}
    
    def get_decay(self) -> float:
        """Get current decay rate (ramps up during warmup)."""
        if self.step_count < self.warmup_steps:
            # Linear ramp from 0 to decay
            return self.decay * (self.step_count / self.warmup_steps)
        return self.decay
    
    @torch.no_grad()
    def update(self, model: Optional[nn.Module] = None):
        """
        Update EMA tensors.
        Call this after each optimizer step.
        """
        if model is not None:
            self.model = model
        decay = self.get_decay()
        self.step_count += 1
        
        for name, t in ema_tensors(self.model):
            s = self.shadow_params.get(name)
            if s is None:
                continue
            if s.is_floating_point():
                s.mul_(decay).add_(t.detach().to(s.dtype), alpha=1.0 - decay)
            else:
                s.copy_(t.detach())
    
    def apply_shadow(self, model: Optional[nn.Module] = None):
        """
        Load EMA tensors into model (for evaluation).
        Backs up current tensors so they can be restored.
        """
        target_model = model if model is not None else self.model
        self.backup_params = {}
        for name, t in ema_tensors(target_model):
            if name in self.shadow_params:
                self.backup_params[name] = t.data.clone()
                t.data.copy_(self.shadow_params[name].to(device=t.device, dtype=t.dtype))
    
    def restore(self, model: Optional[nn.Module] = None):
        """
        Restore original (training) tensors after evaluation.
        """
        target_model = model if model is not None else self.model
        for name, t in ema_tensors(target_model):
            if name in self.backup_params:
                t.data.copy_(self.backup_params[name])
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
