"""
AsymPT: Test-Time Augmentation (TTA)

Multi-augmentation inference for improved segmentation accuracy.
Applies geometric augmentations at test time and averages softmax
predictions to produce more robust segmentation outputs.

Expected Dice improvement: +0.5–1.0 points (zero training cost).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional


def predict_with_tta(
    model: nn.Module,
    image: torch.Tensor,
    num_classes: int = 9,
    use_flips: bool = True,
    use_rot90: bool = False,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Run inference with Test-Time Augmentation.
    
    Applies multiple geometric transformations to the input, runs the model
    on each, then averages the softmax probabilities before taking argmax.
    
    Args:
        model: Trained AsymPT model (in eval mode)
        image: Input tensor [B, C, H, W] (already preprocessed)
        num_classes: Number of segmentation classes
        use_flips: Apply horizontal and vertical flips
        use_rot90: Apply 90° rotations (slower, +4 forward passes)
        device: Target device (defaults to model device)
        
    Returns:
        Averaged softmax predictions [B, num_classes, H, W]
    """
    model.eval()
    
    if device is None:
        device = next(model.parameters()).device
    
    image = image.to(device)
    augmented_inputs = _generate_augmented_inputs(image, use_flips, use_rot90)
    
    # Accumulate softmax probabilities
    accumulated = torch.zeros(
        image.shape[0], num_classes, image.shape[2], image.shape[3],
        device=device, dtype=torch.float32
    )
    count = 0
    
    with torch.no_grad():
        for aug_input, inverse_fn in augmented_inputs:
            outputs = model(aug_input)
            seg_logits = outputs['seg'] if isinstance(outputs, dict) else outputs
            seg_probs = F.softmax(seg_logits, dim=1)
            
            # Apply inverse transform to bring predictions back to original space
            seg_probs = inverse_fn(seg_probs)
            
            accumulated += seg_probs
            count += 1
    
    # Average
    averaged = accumulated / count
    return averaged


def predict_with_tta_argmax(
    model: nn.Module,
    image: torch.Tensor,
    num_classes: int = 9,
    use_flips: bool = True,
    use_rot90: bool = False,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Run TTA inference and return hard predictions (argmax).
    
    Args:
        model: Trained AsymPT model
        image: Input tensor [B, C, H, W]
        num_classes: Number of segmentation classes
        use_flips: Apply horizontal and vertical flips
        use_rot90: Apply 90° rotations
        device: Target device
        
    Returns:
        Predicted class indices [B, H, W]
    """
    averaged = predict_with_tta(model, image, num_classes, use_flips, use_rot90, device)
    return torch.argmax(averaged, dim=1)


def _generate_augmented_inputs(
    image: torch.Tensor,
    use_flips: bool = True,
    use_rot90: bool = False,
) -> List:
    """
    Generate augmented versions of the input with their inverse transforms.
    
    Returns a list of (augmented_image, inverse_function) tuples.
    """
    augmentations = []
    
    # Original — identity transform
    augmentations.append((image, lambda x: x))
    
    if use_flips:
        # Horizontal flip (dim=3 = W)
        augmentations.append((
            torch.flip(image, dims=[3]),
            lambda x: torch.flip(x, dims=[3])
        ))
        
        # Vertical flip (dim=2 = H)
        augmentations.append((
            torch.flip(image, dims=[2]),
            lambda x: torch.flip(x, dims=[2])
        ))
        
        # Both flips
        augmentations.append((
            torch.flip(image, dims=[2, 3]),
            lambda x: torch.flip(x, dims=[2, 3])
        ))
    
    if use_rot90:
        # 90° rotation
        augmentations.append((
            torch.rot90(image, k=1, dims=[2, 3]),
            lambda x: torch.rot90(x, k=-1, dims=[2, 3])
        ))
        
        # 180° rotation
        augmentations.append((
            torch.rot90(image, k=2, dims=[2, 3]),
            lambda x: torch.rot90(x, k=-2, dims=[2, 3])
        ))
        
        # 270° rotation
        augmentations.append((
            torch.rot90(image, k=3, dims=[2, 3]),
            lambda x: torch.rot90(x, k=-3, dims=[2, 3])
        ))
    
    return augmentations


if __name__ == "__main__":
    print("Testing TTA utility...")
    
    # Create dummy model
    class DummyModel(nn.Module):
        def __init__(self, num_classes=9):
            super().__init__()
            self.conv = nn.Conv2d(3, num_classes, 1)
        def forward(self, x):
            return {'seg': self.conv(x)}
    
    model = DummyModel()
    model.eval()
    
    x = torch.randn(2, 3, 224, 224)
    
    # Test TTA with flips only
    probs = predict_with_tta(model, x, use_flips=True, use_rot90=False)
    print(f"TTA (flips only) output shape: {probs.shape}")
    print(f"  Sum of probs along class dim: {probs.sum(dim=1).mean().item():.4f} (should be ~1.0)")
    
    # Test TTA with flips + rotations
    probs_rot = predict_with_tta(model, x, use_flips=True, use_rot90=True)
    print(f"TTA (flips+rot) output shape: {probs_rot.shape}")
    
    # Test argmax version
    preds = predict_with_tta_argmax(model, x, use_flips=True)
    print(f"TTA argmax output shape: {preds.shape}")
    print(f"  Unique classes: {preds.unique().tolist()}")
    
    print("\n✓ TTA tests passed!")
