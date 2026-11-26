"""
AsymPT: Dual Swin Transformer Block

Implements the pure Transformer bottleneck at 14×14 resolution
for maximum global reasoning capability.

At this low resolution, Transformers are computationally efficient
while providing crucial global context for the decoder.
"""

import torch
import torch.nn as nn
from timm.models.swin_transformer import SwinTransformerBlock
from typing import Optional, Tuple


class DualSwinBlock(nn.Module):
    """
    Dual Swin Transformer Block for 14×14 bottleneck.
    
    This pure Transformer component maximizes global reasoning at low resolution
    where computational cost is manageable (14×14 = 196 tokens).
    
    Architecture:
    - 4-6 Swin Transformer blocks with alternating shift
    - Global context aggregation via attention
    - Optional Global Context Vector (GCV) output for decoder guidance
    
    Args:
        dim: Feature dimension
        input_resolution: Spatial resolution (H, W)
        num_heads: Number of attention heads
        window_size: Window size for attention
        num_blocks: Number of Swin Transformer blocks
        mlp_ratio: MLP expansion ratio
        drop_path: Stochastic depth drop rate
        output_gcv: Whether to output Global Context Vector
    """
    
    def __init__(
        self,
        dim: int = 192,
        input_resolution: Tuple[int, int] = (14, 14),
        num_heads: int = 8,
        window_size: int = 7,
        num_blocks: int = 4,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.1,
        output_gcv: bool = True
    ):
        super().__init__()
        
        self.dim = dim
        self.input_resolution = input_resolution
        self.output_gcv = output_gcv
        
        # Pre-normalization
        self.pre_norm = nn.LayerNorm(dim)
        
        # Stack of Swin Transformer blocks with alternating shift
        self.blocks = nn.ModuleList()
        
        # Linearly increasing drop path rate
        dpr = [x.item() for x in torch.linspace(0, drop_path, num_blocks)]
        
        for i in range(num_blocks):
            # Alternate between no shift (0) and shifted (window_size // 2)
            shift_size = 0 if (i % 2 == 0) else window_size // 2
            
            self.blocks.append(
                SwinTransformerBlock(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=shift_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    attn_drop=0.0,
                    drop_path=dpr[i],
                )
            )
        
        # Post-normalization
        self.post_norm = nn.LayerNorm(dim)
        
        # Global Context Vector generation
        if output_gcv:
            self.gcv_pool = nn.AdaptiveAvgPool2d(1)
            self.gcv_proj = nn.Sequential(
                nn.Linear(dim, dim),
                nn.LayerNorm(dim),
                nn.GELU()
            )
    
    def forward(
        self, 
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            features: Processed features [B, C, H, W]
            gcv: Global Context Vector [B, C] (if output_gcv=True)
        """
        B, C, H, W = x.shape
        
        # Reshape: [B, C, H, W] -> [B, H, W, C] for Swin Transformer
        x = x.permute(0, 2, 3, 1).contiguous()
        
        # Flatten for normalization: [B, H, W, C] -> [B, H*W, C]
        x = x.view(B, H*W, C)
        x = self.pre_norm(x)
        
        # Reshape back for Swin blocks: [B, H*W, C] -> [B, H, W, C]
        x = x.view(B, H, W, C)
        
        # Apply Swin Transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Flatten for post-norm: [B, H, W, C] -> [B, H*W, C]
        x = x.view(B, H*W, C)
        x = self.post_norm(x)
        
        # Reshape back to CNN format: [B, H*W, C] -> [B, C, H, W]
        features = x.transpose(1, 2).view(B, C, H, W)
        
        # Generate Global Context Vector if requested
        gcv = None
        if self.output_gcv:
            pooled = self.gcv_pool(features).flatten(1)  # [B, C]
            gcv = self.gcv_proj(pooled)  # [B, C]
        
        return features, gcv


class ConvBottleneck(nn.Module):
    """
    Convolutional replacement for DualSwinBlock (ablation: no attention at 14x14).

    Same interface as DualSwinBlock and about the same size as the model's
    default 6-block Swin bottleneck (4.79 M vs 4.81 M parameters at dim 256). Each block is a residual pair of 3x3 convolutions (no bias):
    ``x -> SiLU(x + SiLU(BN(conv(SiLU(BN(conv(x)))))))``.

    Args:
        dim: Feature dimension
        num_blocks: Number of residual blocks
        output_gcv: Whether to output the Global Context Vector (same head as
            DualSwinBlock: global average pool, Linear, LayerNorm, GELU)

    forward returns (features [B, C, H, W], gcv [B, C] or None).
    """

    def __init__(self, dim: int = 256, num_blocks: int = 4, output_gcv: bool = True):
        super().__init__()
        self.dim = dim
        self.output_gcv = output_gcv
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(dim),
                nn.SiLU(inplace=True),
                nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(dim),
                nn.SiLU(inplace=True),
            )
            for _ in range(num_blocks)
        ])
        self.act = nn.SiLU()
        if output_gcv:
            self.gcv_pool = nn.AdaptiveAvgPool2d(1)
            self.gcv_proj = nn.Sequential(
                nn.Linear(dim, dim),
                nn.LayerNorm(dim),
                nn.GELU()
            )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        for block in self.blocks:
            x = self.act(x + block(x))
        gcv = None
        if self.output_gcv:
            gcv = self.gcv_proj(self.gcv_pool(x).flatten(1))
        return x, gcv


class GlobalContextInjector(nn.Module):
    """
    Injects Global Context Vector into decoder features.
    
    The GCV provides semantic guidance for the decoder without
    being the primary feature pathway (avoiding the 7×7 bottleneck issue).
    
    Injection methods:
    - 'add': Broadcast and add GCV to spatial features
    - 'concat': Concatenate GCV and project
    - 'scale': Use GCV as scaling factors (channel attention style)
    """
    
    def __init__(
        self,
        feature_dim: int,
        gcv_dim: int,
        method: str = 'scale'
    ):
        super().__init__()
        
        self.method = method
        
        if method == 'concat':
            self.proj = nn.Sequential(
                nn.Conv2d(feature_dim + gcv_dim, feature_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(feature_dim),
                nn.SiLU(inplace=True)
            )
        elif method == 'scale':
            # Project GCV to scaling factors
            self.scale_proj = nn.Sequential(
                nn.Linear(gcv_dim, feature_dim),
                nn.Sigmoid()
            )
            self.bias_proj = nn.Sequential(
                nn.Linear(gcv_dim, feature_dim),
                nn.Tanh()
            )
        elif method == 'add':
            self.proj = nn.Linear(gcv_dim, feature_dim) if gcv_dim != feature_dim else nn.Identity()
    
    def forward(
        self, 
        features: torch.Tensor, 
        gcv: torch.Tensor
    ) -> torch.Tensor:
        """
        Inject GCV into features.
        
        Args:
            features: Spatial features [B, C, H, W]
            gcv: Global Context Vector [B, C_gcv]
            
        Returns:
            Enhanced features [B, C, H, W]
        """
        B, C, H, W = features.shape
        
        if self.method == 'concat':
            # Broadcast GCV and concatenate
            gcv_broadcast = gcv.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
            combined = torch.cat([features, gcv_broadcast], dim=1)
            return self.proj(combined)
        
        elif self.method == 'scale':
            # Channel-wise scaling (like FiLM conditioning)
            scale = self.scale_proj(gcv).unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
            bias = self.bias_proj(gcv).unsqueeze(-1).unsqueeze(-1)   # [B, C, 1, 1]
            return features * scale + bias
        
        elif self.method == 'add':
            # Simple broadcast add
            gcv_proj = self.proj(gcv).unsqueeze(-1).unsqueeze(-1)
            return features + gcv_proj
        
        return features


if __name__ == "__main__":
    # Test the Dual Swin Block
    print("Testing DualSwinBlock...")
    
    block = DualSwinBlock(
        dim=192,
        input_resolution=(14, 14),
        num_heads=8,
        window_size=7,
        num_blocks=4,
        output_gcv=True
    )
    
    # Test input
    x = torch.randn(2, 192, 14, 14)
    
    # Forward pass
    features, gcv = block(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output features shape: {features.shape}")
    print(f"Global Context Vector shape: {gcv.shape}")
    
    # Parameter count
    params = sum(p.numel() for p in block.parameters())
    print(f"Total parameters: {params:,}")
    
    # Test GCV Injector
    print("\nTesting GlobalContextInjector...")
    
    injector = GlobalContextInjector(
        feature_dim=128,
        gcv_dim=192,
        method='scale'
    )
    
    decoder_feat = torch.randn(2, 128, 28, 28)
    enhanced = injector(decoder_feat, gcv)
    
    print(f"Decoder features shape: {decoder_feat.shape}")
    print(f"Enhanced features shape: {enhanced.shape}")
