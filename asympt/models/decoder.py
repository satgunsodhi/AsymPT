"""
AsymPT: U-Net Style Decoder with Adaptive Skip Connections

Multi-resolution decoder with skip connections from encoder and hybrid blocks.
Implements attention gates for adaptive skip connection fusion.

Decoder Path:
- 14×14 → 28×28: Upsample + Skip from hybrid block (28×28)
- 28×28 → 56×56: Upsample + Skip from encoder (56×56)
- 56×56 → 112×112: Upsample + Optional skip
- 112×112 → 224×224: Final upsampling + Segmentation head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List


class ConvBlock(nn.Module):
    """Standard convolution block with BatchNorm and activation."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
        use_bn: bool = True,
        activation: str = 'silu'
    ):
        super().__init__()
        
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=not use_bn)
        ]
        
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
        
        if activation == 'silu':
            layers.append(nn.SiLU(inplace=True))
        elif activation == 'relu':
            layers.append(nn.ReLU(inplace=True))
        elif activation == 'gelu':
            layers.append(nn.GELU())
        
        self.block = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DoubleConv(nn.Module):
    """Double convolution block (conv -> bn -> act -> conv -> bn -> act)."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mid_channels: Optional[int] = None
    ):
        super().__init__()
        
        if mid_channels is None:
            mid_channels = out_channels
        
        self.double_conv = nn.Sequential(
            ConvBlock(in_channels, mid_channels),
            ConvBlock(mid_channels, out_channels)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class AttentionGate(nn.Module):
    """
    Attention Gate for adaptive skip connection fusion.
    
    Learns to focus on relevant spatial regions of skip connection
    based on the gating signal from decoder features.
    
    Reference: Attention U-Net (Oktay et al., 2018)
    """
    
    def __init__(
        self,
        gate_channels: int,
        skip_channels: int,
        inter_channels: Optional[int] = None
    ):
        super().__init__()
        
        if inter_channels is None:
            inter_channels = skip_channels // 2
        
        # Transform gate signal
        self.W_g = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels)
        )
        
        # Transform skip connection
        self.W_x = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels)
        )
        
        # Attention computation
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(
        self, 
        gate: torch.Tensor, 
        skip: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply attention to skip connection.
        
        Args:
            gate: Gating signal from decoder [B, C_g, H, W]
            skip: Skip connection features [B, C_s, H_s, W_s]
            
        Returns:
            Attended skip features [B, C_s, H_s, W_s]
        """
        # Upsample gate if needed to match skip resolution
        if gate.shape[2:] != skip.shape[2:]:
            gate = F.interpolate(gate, size=skip.shape[2:], mode='bilinear', align_corners=True)
        
        g = self.W_g(gate)
        x = self.W_x(skip)
        
        # Attention weights
        psi = self.relu(g + x)
        psi = self.psi(psi)
        
        # Apply attention
        return skip * psi


class DecoderBlock(nn.Module):
    """
    Single decoder block with upsampling and skip connection fusion.
    
    Architecture:
    1. Upsample decoder features
    2. Apply attention gate to skip connection
    3. Concatenate and process with double conv
    """
    
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        use_attention: bool = True,
        scale_factor: int = 2
    ):
        super().__init__()
        
        self.scale_factor = scale_factor
        self.use_attention = use_attention
        
        # Upsampling
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True)
        )
        
        # Attention gate for skip connection
        if use_attention and skip_channels > 0:
            self.attention: Optional[AttentionGate] = AttentionGate(
                gate_channels=in_channels,
                skip_channels=skip_channels
            )
        else:
            self.attention = None
        
        # Feature fusion
        fusion_in = in_channels + skip_channels if skip_channels > 0 else in_channels
        self.conv = DoubleConv(fusion_in, out_channels)
    
    def forward(
        self, 
        x: torch.Tensor, 
        skip: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Decode with optional skip connection.
        
        Args:
            x: Decoder features from previous level
            skip: Skip connection features (optional)
            
        Returns:
            Decoded features
        """
        # Upsample
        x = self.upsample(x)
        
        # Fuse with skip connection if available
        if skip is not None:
            # Apply attention if enabled
            if self.use_attention and self.attention is not None:
                skip = self.attention(x, skip)
            
            # Ensure spatial dimensions match
            assert skip is not None
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=True)
            
            x = torch.cat([x, skip], dim=1)
        
        return self.conv(x)


class AFNetDecoder(nn.Module):
    """
    AsymPT Multi-Resolution Decoder.
    
    Decoder architecture:
    - Level 0: 14×14 → 28×28 (bottleneck → mid-resolution)
    - Level 1: 28×28 → 56×56 (mid → high-resolution)
    - Level 2: 56×56 → 112×112 (intermediate upsampling)
    - Level 3: 112×112 → 224×224 (final resolution)
    
    Skip connections come from:
    - Hybrid block output (28×28)
    - Encoder features (56×56)
    
    Global Context Vector (GCV) is injected at the bottleneck level
    for semantic guidance.
    """
    
    def __init__(
        self,
        encoder_channels: Dict[str, int],
        hybrid_channels: int = 128,
        bottleneck_channels: int = 256,
        decoder_channels: List[int] = [256, 128, 64, 32],
        num_classes: int = 9,
        use_attention: bool = True,
        gcv_dim: Optional[int] = None,
        skip_112_channels: int = 0
    ):
        super().__init__()
        
        self.use_gcv = gcv_dim is not None
        
        # GCV injection at bottleneck
        if self.use_gcv and gcv_dim is not None:
            self.gcv_proj = nn.Sequential(
                nn.Linear(gcv_dim, bottleneck_channels),
                nn.LayerNorm(bottleneck_channels),
                nn.GELU()
            )
            self.gcv_gate = nn.Sequential(
                nn.Linear(gcv_dim, bottleneck_channels),
                nn.Sigmoid()
            )
        
        # Decoder blocks
        # Level 0: 14×14 → 28×28, skip from hybrid block
        self.decoder0 = DecoderBlock(
            in_channels=bottleneck_channels,
            skip_channels=hybrid_channels,
            out_channels=decoder_channels[0],
            use_attention=use_attention
        )
        
        # Level 1: 28×28 → 56×56, skip from encoder f1
        self.decoder1 = DecoderBlock(
            in_channels=decoder_channels[0],
            skip_channels=encoder_channels.get('f1', 64),
            out_channels=decoder_channels[1],
            use_attention=use_attention
        )
        
        # Level 2: 56×56 → 112×112, with optional 112×112 skip from upsampled F1
        self.decoder2 = DecoderBlock(
            in_channels=decoder_channels[1],
            skip_channels=skip_112_channels,
            out_channels=decoder_channels[2],
            use_attention=use_attention and skip_112_channels > 0
        )
        
        # Level 3: 112×112 → 224×224, no skip
        self.decoder3 = DecoderBlock(
            in_channels=decoder_channels[2],
            skip_channels=0,
            out_channels=decoder_channels[3],
            use_attention=False
        )
        
        # Segmentation head
        self.seg_head = nn.Sequential(
            nn.Conv2d(decoder_channels[3], decoder_channels[3], kernel_size=3, padding=1),
            nn.BatchNorm2d(decoder_channels[3]),
            nn.SiLU(inplace=True),
            nn.Conv2d(decoder_channels[3], num_classes, kernel_size=1)
        )
        
        # Deep supervision heads (optional, for training)
        self.deep_supervision = nn.ModuleDict({
            'ds1': nn.Conv2d(decoder_channels[0], num_classes, kernel_size=1),  # 28×28
            'ds2': nn.Conv2d(decoder_channels[1], num_classes, kernel_size=1),  # 56×56
        })
    
    def forward(
        self,
        bottleneck_features: torch.Tensor,
        skip_hybrid: torch.Tensor,
        skip_encoder: torch.Tensor,
        gcv: Optional[torch.Tensor] = None,
        skip_112: Optional[torch.Tensor] = None,
        return_deep_supervision: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Decode features to segmentation map.
        
        Args:
            bottleneck_features: Features from Swin block [B, C, 14, 14]
            skip_hybrid: Features from hybrid block [B, C, 28, 28]
            skip_encoder: Features from encoder [B, C, 56, 56]
            gcv: Global Context Vector [B, C_gcv] (optional)
            return_deep_supervision: Whether to return intermediate outputs
            
        Returns:
            Dictionary containing:
            - 'seg': Final segmentation [B, num_classes, 224, 224]
            - 'ds1': Deep supervision output 1 (if return_deep_supervision)
            - 'ds2': Deep supervision output 2 (if return_deep_supervision)
        """
        outputs = {}
        
        # Inject GCV if available
        x = bottleneck_features
        if self.use_gcv and gcv is not None:
            B, C, H, W = x.shape
            gcv_feat = self.gcv_proj(gcv)  # [B, C]
            gcv_gate = self.gcv_gate(gcv)   # [B, C]
            
            # Broadcast and apply
            gcv_feat = gcv_feat.unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
            gcv_gate = gcv_gate.unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
            
            x = x * gcv_gate + gcv_feat * (1 - gcv_gate)
        
        # Decode level 0: 14×14 → 28×28
        d0 = self.decoder0(x, skip_hybrid)
        
        # Decode level 1: 28×28 → 56×56
        d1 = self.decoder1(d0, skip_encoder)
        
        # Decode level 2: 56×56 → 112×112 (with optional 112×112 skip)
        d2 = self.decoder2(d1, skip_112)
        
        # Decode level 3: 112×112 → 224×224
        d3 = self.decoder3(d2, None)
        
        # Final segmentation
        seg_out = self.seg_head(d3)
        outputs['seg'] = seg_out
        
        # Deep supervision outputs — match final seg resolution dynamically
        if return_deep_supervision:
            target_size = seg_out.shape[2:]  # (H, W) of final output
            outputs['ds1'] = F.interpolate(
                self.deep_supervision['ds1'](d0),
                size=target_size,
                mode='bilinear',
                align_corners=True
            )
            outputs['ds2'] = F.interpolate(
                self.deep_supervision['ds2'](d1),
                size=target_size,
                mode='bilinear',
                align_corners=True
            )
        
        return outputs


if __name__ == "__main__":
    # Test the decoder
    print("Testing AsymPT Decoder...")
    
    encoder_channels = {'f1': 64, 'f2': 128, 'f3': 256, 'f4': 384}
    
    decoder = AFNetDecoder(
        encoder_channels=encoder_channels,
        hybrid_channels=128,
        bottleneck_channels=256,
        num_classes=9,
        gcv_dim=192
    )
    
    # Test inputs
    bottleneck = torch.randn(2, 256, 14, 14)
    skip_hybrid = torch.randn(2, 128, 28, 28)
    skip_encoder = torch.randn(2, 64, 56, 56)
    gcv = torch.randn(2, 192)
    
    # Forward pass
    outputs = decoder(
        bottleneck, skip_hybrid, skip_encoder, gcv,
        return_deep_supervision=True
    )
    
    print("\nDecoder outputs:")
    for name, out in outputs.items():
        print(f"  {name}: {out.shape}")
    
    # Parameter count
    params = sum(p.numel() for p in decoder.parameters())
    print(f"\nTotal parameters: {params:,}")
