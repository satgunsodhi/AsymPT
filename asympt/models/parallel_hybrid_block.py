"""
AsymPT: Parallel Hybrid Block

Core innovation of AsymPT - implements parallel CNN and Transformer branches
with gated fusion at the optimal 28×28 resolution.

The gated fusion mechanism learns channel-wise attention weights:
- α ≈ 1: Trust CNN features (e.g., at boundaries)
- α ≈ 0: Trust Transformer features (e.g., in uniform regions)

Mathematical formulation:
F_fused = α ⊙ F_CNN + (1-α) ⊙ F_Trans
where α = σ(MLP(GAP([F_CNN; F_Trans])))
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.swin_transformer import SwinTransformerBlock
from typing import Tuple, Optional


class DepthwiseSeparableConv(nn.Module):
    """Efficient depthwise separable convolution block."""
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1
    ):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, 
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding, 
            groups=in_channels,
            bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, 
            kernel_size=1, 
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class CNNBranch(nn.Module):
    """
    CNN Branch for capturing local spatial details.
    Uses depthwise separable convolutions for efficiency.
    """
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        num_blocks: int = 2
    ):
        super().__init__()
        
        layers = []
        current_channels = in_channels
        
        for i in range(num_blocks):
            is_last = (i == num_blocks - 1)
            next_channels = out_channels if is_last else current_channels
            
            layers.append(DepthwiseSeparableConv(current_channels, next_channels))
            current_channels = next_channels
        
        self.layers = nn.Sequential(*layers)
        
        # Residual connection with channel adjustment if needed
        self.residual = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        ) if in_channels != out_channels else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x) + self.residual(x)


class TransformerBranch(nn.Module):
    """
    Transformer Branch for capturing global context.
    Uses Swin Transformer blocks with shifted windows.
    """
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int,
        img_size: int = 28,
        num_heads: int = 4,
        window_size: int = 7,
        mlp_ratio: float = 4.0,
        num_blocks: int = 2
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.img_size = img_size
        
        # Pre-normalization
        self.pre_norm = nn.LayerNorm(in_channels)
        
        # Swin Transformer blocks with alternating shift
        self.swin_blocks = nn.ModuleList()
        for i in range(num_blocks):
            shift_size = 0 if (i % 2 == 0) else window_size // 2
            self.swin_blocks.append(
                SwinTransformerBlock(
                    dim=in_channels,
                    input_resolution=(img_size, img_size),
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=shift_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    attn_drop=0.0,
                    drop_path=0.15,
                )
            )
        
        # Project to output channels
        self.proj = nn.Linear(in_channels, out_channels)
        self.post_norm = nn.LayerNorm(out_channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        
        # Reshape: [B, C, H, W] -> [B, H, W, C] for Swin Transformer
        x = x.permute(0, 2, 3, 1).contiguous()
        
        # Flatten for normalization: [B, H, W, C] -> [B, H*W, C]
        x = x.view(B, H*W, C)
        x = self.pre_norm(x)
        
        # Reshape back for Swin blocks: [B, H*W, C] -> [B, H, W, C]
        x = x.view(B, H, W, C)
        
        # Apply Swin Transformer blocks
        for block in self.swin_blocks:
            x = block(x)
        
        # Flatten for projection: [B, H, W, C] -> [B, H*W, C]
        x = x.view(B, H*W, C)
        
        # Project and post-normalize
        x = self.proj(x)
        x = self.post_norm(x)
        
        # Reshape back to CNN format: [B, H*W, C] -> [B, C, H, W]
        x = x.transpose(1, 2).view(B, self.out_channels, H, W)
        
        return x


class GatedFusion(nn.Module):
    """
    Gated Fusion mechanism for combining CNN and Transformer features.
    
    Learns channel-wise attention weights to adaptively combine features:
    - High weights for CNN when local details matter (boundaries)
    - High weights for Transformer when global context matters (uniform regions)
    
    Args:
        channels: Channels of each branch
        reduction: Bottleneck reduction of the gate MLP
        gated: If False (ablation), no gate is built and the two branches are
            simply concatenated and passed through the fusion convolution.
    """
    
    def __init__(self, channels: int, reduction: int = 4, gated: bool = True):
        super().__init__()
        
        self.gated = gated
        
        # Channel attention for gating
        if gated:
            self.gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(channels * 2, channels // reduction),
                nn.ReLU(inplace=True),
                nn.Linear(channels // reduction, channels * 2),
                nn.Sigmoid()
            )
        
        # Final fusion convolution
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )
    
    def forward(
        self, 
        cnn_feat: torch.Tensor, 
        trans_feat: torch.Tensor
    ) -> torch.Tensor:
        if not self.gated:
            return self.fusion_conv(torch.cat([cnn_feat, trans_feat], dim=1))
        
        B, C, H, W = cnn_feat.shape
        
        # Concatenate features for gate computation
        combined = torch.cat([cnn_feat, trans_feat], dim=1)  # [B, 2C, H, W]
        
        # Compute gates
        gates = self.gate(combined)  # [B, 2C]
        gates = gates.view(B, 2 * C, 1, 1)
        
        gate_cnn = gates[:, :C, :, :]
        gate_trans = gates[:, C:, :, :]
        
        # Apply gated fusion
        gated_cnn = cnn_feat * gate_cnn
        gated_trans = trans_feat * gate_trans
        
        # Combine and fuse
        fused = torch.cat([gated_cnn, gated_trans], dim=1)
        output = self.fusion_conv(fused)
        
        return output


class ParallelHybridBlock(nn.Module):
    """
    Parallel Hybrid Block - Core innovation of AsymPT
    
    Combines CNN (local details) and Transformer (global context) branches
    with gated fusion at the optimal 28×28 resolution.
    
    Architecture:
    ┌─────────────────────────────────────────┐
    │              Input (28×28)              │
    │                   │                     │
    │         ┌─────────┴─────────┐           │
    │         │                   │           │
    │    ┌────▼────┐        ┌────▼────┐       │
    │    │   CNN   │        │  Swin   │       │
    │    │ Branch  │        │ Trans.  │       │
    │    └────┬────┘        └────┬────┘       │
    │         │                   │           │
    │         └─────────┬─────────┘           │
    │                   │                     │
    │           ┌───────▼───────┐             │
    │           │  Gated Fusion │             │
    │           └───────┬───────┘             │
    │                   │                     │
    │             Output (28×28)              │
    └─────────────────────────────────────────┘
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        img_size: Spatial resolution of input (default: 28)
        num_heads: Number of attention heads in Transformer
        window_size: Window size for Swin Transformer
        cnn_blocks: Number of CNN blocks
        trans_blocks: Number of Transformer blocks
        use_transformer: If False (ablation), neither the Transformer branch
            nor the fusion is built and the block returns the CNN branch alone.
        gated: If False (ablation), plain concatenation fusion without the gate.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        img_size: int = 28,
        num_heads: int = 4,
        window_size: int = 7,
        cnn_blocks: int = 2,
        trans_blocks: int = 2,
        use_transformer: bool = True,
        gated: bool = True,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_transformer = use_transformer
        
        # CNN Branch for local details
        self.cnn_branch = CNNBranch(
            in_channels=in_channels,
            out_channels=out_channels,
            num_blocks=cnn_blocks
        )
        
        if use_transformer:
            # Transformer Branch for global context
            self.trans_branch = TransformerBranch(
                in_channels=in_channels,
                out_channels=out_channels,
                img_size=img_size,
                num_heads=num_heads,
                window_size=window_size,
                num_blocks=trans_blocks
            )
            
            # Gated Fusion mechanism
            self.fusion = GatedFusion(out_channels, gated=gated)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass with intermediate feature outputs for analysis.
        
        Returns:
            fused: Final fused features
            cnn_feat: CNN branch features (for visualization)
            trans_feat: Transformer branch features (for visualization);
                None when the Transformer branch is ablated
        """
        # Parallel processing
        cnn_feat = self.cnn_branch(x)
        if not self.use_transformer:
            return cnn_feat, cnn_feat, None
        trans_feat = self.trans_branch(x)
        
        # Gated fusion
        fused = self.fusion(cnn_feat, trans_feat)
        
        return fused, cnn_feat, trans_feat


if __name__ == "__main__":
    # Test the Parallel Hybrid Block
    print("Testing ParallelHybridBlock...")
    
    # Create block
    block = ParallelHybridBlock(
        in_channels=112,  # EfficientNet-B3 stage3 output channels
        out_channels=128,
        img_size=28,
        num_heads=4,
        window_size=7
    )
    
    # Test input
    x = torch.randn(2, 112, 28, 28)
    
    # Forward pass
    fused, cnn_feat, trans_feat = block(x)
    
    print(f"Input shape: {x.shape}")
    print(f"CNN features shape: {cnn_feat.shape}")
    print(f"Transformer features shape: {trans_feat.shape}")
    print(f"Fused output shape: {fused.shape}")
    
    # Parameter count
    params = sum(p.numel() for p in block.parameters())
    print(f"Total parameters: {params:,}")
