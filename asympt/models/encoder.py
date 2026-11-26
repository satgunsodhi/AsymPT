"""
AsymPT: EfficientNet-B3 Encoder with Feature Pyramid

Extracts multi-scale features from input images using EfficientNet-B3.
Outputs feature pyramid at multiple resolutions for the hybrid processing stages.

Feature Pyramid (named by timm stage index; default out_indices=(1, 2, 3, 4)):
- F0: 112×112×24 (stem; only returned when out_indices includes 0)
- F1: 56×56×32 (high-resolution details)
- F2: 28×28×48 (mid-level features) - PRIMARY HYBRID PATHWAY
- F3: 14×14×136 (semantic features) - TRANSFORMER BOTTLENECK
- F4: 7×7×384 (global context only) - AUXILIARY
"""

import torch
import torch.nn as nn
import timm
from typing import Dict, List, Tuple, Optional
from collections import OrderedDict


class EfficientNetEncoder(nn.Module):
    """
    EfficientNet-B3 based encoder for AsymPT.
    
    Architecture stages:
    - Stage 0-1: 224→56, Pure CNN (high resolution)
    - Stage 2-3: 56→28→14, Pure CNN with feature extraction
    - Stage 4: 14→7, Global context extraction
    
    The encoder provides multi-scale features while keeping the
    backbone frozen or fine-tunable based on training strategy.
    
    Args:
        pretrained: Use ImageNet pretrained weights
        freeze_stages: Number of stages to freeze (0-4)
        out_indices: Which timm stages to output features from. Features are
            named by stage index ('f{idx}'), so (1, 2, 3, 4) gives f1..f4 and
            (0, 1, 2, 3, 4) additionally gives the 112×112 stem map 'f0'.
    """
    
    def __init__(
        self,
        pretrained: bool = True,
        freeze_stages: int = 0,
        out_indices: Tuple[int, ...] = (1, 2, 3, 4)
    ):
        super().__init__()
        
        self.out_indices = out_indices
        
        # Load EfficientNet-B3 with features_only mode
        self.backbone = timm.create_model(
            'efficientnet_b3',
            pretrained=pretrained,
            features_only=True,
            out_indices=out_indices
        )
        
        # Get feature info for channel dimensions
        self.feature_info = self.backbone.feature_info
        # Map output indices to actual channel counts
        # Keyed by timm stage index: out_indices=(1,2,3,4) gives f1..f4
        self.out_channels = {
            idx: self.feature_info[idx]['num_chs']
            for idx in out_indices
        }
        
        # Freeze early stages if specified
        if freeze_stages > 0:
            self._freeze_stages(freeze_stages)
    
    def _freeze_stages(self, num_stages: int):
        """Freeze the first num_stages of the backbone."""
        # Get backbone children
        children = list(self.backbone.children())
        
        for i, child in enumerate(children):
            if i < num_stages:
                for param in child.parameters():
                    param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract multi-scale features.
        
        Args:
            x: Input image [B, 3, 224, 224]
            
        Returns:
            Dictionary of features at each scale, named by stage index:
            - 'f0': [B, 24, 112, 112] - Stem (only if 0 is in out_indices)
            - 'f1': [B, 32, 56, 56] - High-res details
            - 'f2': [B, 48, 28, 28] - Mid-level (hybrid pathway)
            - 'f3': [B, 136, 14, 14] - Semantic (transformer bottleneck)
            - 'f4': [B, 384, 7, 7] - Global context (auxiliary)
        """
        features = self.backbone(x)
        
        # Create named dictionary
        feature_dict = {}
        for idx, feat in zip(self.out_indices, features):
            feature_dict[f'f{idx}'] = feat
        
        return feature_dict
    
    def get_output_channels(self) -> Dict[str, int]:
        """Get output channel dimensions for each feature level."""
        return {
            f'f{idx}': ch for idx, ch in self.out_channels.items()
        }


class EncoderWithProjection(nn.Module):
    """
    Encoder with learnable projection layers to standardize channel dimensions.
    
    This wrapper adds 1x1 convolutions to project features to desired dimensions
    for the downstream hybrid blocks and decoder.
    """
    
    def __init__(
        self,
        pretrained: bool = True,
        target_channels: Dict[str, int] = None
    ):
        super().__init__()
        
        # Base encoder
        self.encoder = EfficientNetEncoder(pretrained=pretrained)
        
        # Default target channels if not specified
        if target_channels is None:
            target_channels = {
                'f1': 64,    # 56×56 - for skip connections
                'f2': 128,   # 28×28 - hybrid block input
                'f3': 256,   # 14×14 - transformer block input  
                'f4': 384    # 7×7 - global context
            }
        
        self.target_channels = target_channels
        
        # Projection layers
        encoder_channels = self.encoder.get_output_channels()
        self.projections = nn.ModuleDict()
        
        for key, in_ch in encoder_channels.items():
            out_ch = target_channels.get(key, in_ch)
            if in_ch != out_ch:
                self.projections[key] = nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.SiLU(inplace=True)
                )
            else:
                self.projections[key] = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract and project features.
        
        Args:
            x: Input image [B, 3, 224, 224]
            
        Returns:
            Dictionary of projected features
        """
        features = self.encoder(x)
        
        projected = {}
        for key, feat in features.items():
            projected[key] = self.projections[key](feat)
        
        return projected
    
    def get_output_channels(self) -> Dict[str, int]:
        """Get projected output channel dimensions."""
        return self.target_channels.copy()


if __name__ == "__main__":
    # Test the encoder
    print("Testing EfficientNetEncoder...")
    
    encoder = EfficientNetEncoder(pretrained=False)
    
    x = torch.randn(2, 3, 224, 224)
    features = encoder(x)
    
    print(f"Input shape: {x.shape}")
    print("\nEncoder output channels:", encoder.get_output_channels())
    print("\nFeature shapes:")
    for name, feat in features.items():
        print(f"  {name}: {feat.shape}")
    
    # Parameter count
    params = sum(p.numel() for p in encoder.parameters())
    print(f"\nTotal parameters: {params:,}")
    
    # Test with projection
    print("\n" + "="*50)
    print("Testing EncoderWithProjection...")
    
    encoder_proj = EncoderWithProjection(pretrained=False)
    features_proj = encoder_proj(x)
    
    print("\nProjected feature shapes:")
    for name, feat in features_proj.items():
        print(f"  {name}: {feat.shape}")
