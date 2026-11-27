"""
AsymPT: multi-scale CNN encoder (EfficientNet-B3 by default, ConvNeXt-Tiny optional)

Extracts multi-scale features with a timm backbone (`encoder_name`, see ENCODERS) and
names each feature by its stride, never by timm stage index or list position:
'f{log2(stride) - 1}'. Both encoders give the same grid at 224² input:

| name | stride | grid    | EfficientNet-B3 (stage, ch) | ConvNeXt-Tiny (stage, ch) |
|------|--------|---------|-----------------------------|---------------------------|
| f0   | 2      | 112×112 | 0, 24 (only with stem=True) | none (no stride-2 map)    |
| f1   | 4      | 56×56   | 1, 32                       | 0, 96                     |
| f2   | 8      | 28×28   | 2, 48 (hybrid pathway)      | 1, 192                    |
| f3   | 16     | 14×14   | 3, 136 (Swin bottleneck)    | 2, 384                    |
| f4   | 32     | 7×7     | 4, 384 (global context)     | 3, 768                    |
"""

import math
import torch
import torch.nn as nn
import timm
from typing import Dict, List, Tuple, Optional
from collections import OrderedDict


# Selectable backbones (name -> timm model id)
ENCODERS = {
    'efficientnet_b3': 'efficientnet_b3',
    'convnext_tiny': 'convnext_tiny.fb_in22k_ft_in1k',
}
# timm stage indices of the stride 4/8/16/32 features, and of the stride-2 stem
# (None when the backbone has no stride-2 feature map).
_DEFAULT_OUT_INDICES = {'efficientnet_b3': (1, 2, 3, 4), 'convnext_tiny': (0, 1, 2, 3)}
_STEM_INDEX = {'efficientnet_b3': 0, 'convnext_tiny': None}


class EfficientNetEncoder(nn.Module):
    """
    Multi-scale encoder for AsymPT (EfficientNet-B3 by default, ConvNeXt-Tiny optional).

    Features are named by stride, 'f{log2(stride) - 1}': f0 = stride 2, f1 = 4,
    f2 = 8, f3 = 16, f4 = 32. For EfficientNet-B3 this equals the timm stage index.
    
    Architecture stages:
    - Stage 0-1: 224→56, Pure CNN (high resolution)
    - Stage 2-3: 56→28→14, Pure CNN with feature extraction
    - Stage 4: 14→7, Global context extraction
    
    The encoder provides multi-scale features while keeping the
    backbone frozen or fine-tunable based on training strategy.
    
    Args:
        pretrained: Use ImageNet pretrained weights
        freeze_stages: Number of stages to freeze (0-4)
        out_indices: Which timm stages to output features from. None means the
            stages at strides 4, 8, 16, 32 (EfficientNet (1, 2, 3, 4), ConvNeXt
            (0, 1, 2, 3)); an explicit tuple is used as given.
        model_name: Key of ENCODERS.
        stem: Also return the stride-2 map 'f0'; ValueError if the backbone has none,
            or if out_indices is also given.
    """
    
    def __init__(
        self,
        pretrained: bool = True,
        freeze_stages: int = 0,
        out_indices: Optional[Tuple[int, ...]] = None,
        model_name: str = 'efficientnet_b3',
        stem: bool = False
    ):
        super().__init__()
        
        if model_name not in ENCODERS:
            raise ValueError(
                f"encoder_name must be one of {sorted(ENCODERS)}, got {model_name!r}"
            )
        if stem and out_indices is not None:
            raise ValueError("stem=True picks the out_indices itself; do not also pass out_indices")
        if out_indices is None:
            out_indices = _DEFAULT_OUT_INDICES[model_name]
            if stem:
                if _STEM_INDEX[model_name] is None:
                    raise ValueError(
                        f"{model_name} has no stride-2 feature map, so a stem skip is unavailable"
                    )
                out_indices = (_STEM_INDEX[model_name],) + tuple(out_indices)
        self.out_indices = tuple(out_indices)
        self.model_name = model_name
        
        self.backbone = timm.create_model(
            ENCODERS[model_name],
            pretrained=pretrained,
            features_only=True,
            out_indices=self.out_indices
        )
        
        # Name each feature by its stride (never by list position)
        self.feature_info = self.backbone.feature_info
        reductions = self.feature_info.reduction()
        channels = self.feature_info.channels()
        self.feature_names = [f'f{int(math.log2(r)) - 1}' for r in reductions]
        self.out_channels = dict(zip(self.feature_names, channels))
        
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
            Dictionary of features named by stride ('f{log2(stride) - 1}'), e.g. at 224²
            input for EfficientNet-B3 / ConvNeXt-Tiny:
            - 'f0': [B, 24, 112, 112] - stride 2 (EfficientNet-B3 with stem=True only)
            - 'f1': [B, 32 / 96, 56, 56] - stride 4
            - 'f2': [B, 48 / 192, 28, 28] - stride 8 (hybrid pathway)
            - 'f3': [B, 136 / 384, 14, 14] - stride 16 (transformer bottleneck)
            - 'f4': [B, 384 / 768, 7, 7] - stride 32 (global context)
        """
        features = self.backbone(x)
        
        # Create named dictionary
        feature_dict = {}
        for name, feat in zip(self.feature_names, features):
            feature_dict[name] = feat
        
        return feature_dict
    
    def get_output_channels(self) -> Dict[str, int]:
        """Get output channel dimensions for each feature level."""
        return dict(self.out_channels)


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
