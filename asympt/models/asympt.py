"""
AsymPT: Complete Model Architecture

Asymmetric Parallel Transformer for Medical Image Segmentation

This is the main model class that integrates all components:
1. EfficientNet-B3 Encoder (multi-scale feature extraction)
2. Parallel Hybrid Block (28×28 - CNN + Transformer fusion)
3. Dual Swin Block (14×14 - pure Transformer bottleneck)
4. U-Net Decoder (multi-resolution upsampling with skip connections)

Architecture Flow:
┌─────────────────────────────────────────────────────────────────────┐
│                         Input Image (224×224)                       │
│                                │                                    │
│                    ┌───────────▼───────────┐                        │
│                    │  EfficientNet Encoder │                        │
│                    │   (Multi-scale CNN)   │                        │
│                    └───────────┬───────────┘                        │
│                                │                                    │
│              F1(56×56)  F2(28×28)  F3(14×14)  F4(7×7)               │
│                  │         │          │         │                   │
│                  │    ┌────▼────┐     │         │                   │
│                  │    │ Parallel│     │         │                   │
│                  │    │ Hybrid  │     │         │                   │
│                  │    │  Block  │     │         │                   │
│                  │    └────┬────┘     │         │                   │
│                  │         │          │         │                   │
│                  │         │    ┌─────▼─────┐   │                   │
│                  │         │    │ Dual Swin │◄──┘ (context only)    │
│                  │         │    │   Block   │                       │
│                  │         │    └─────┬─────┘                       │
│                  │         │          │                             │
│                  │         │          ▼                             │
│                  │    ┌────────────────────────┐                    │
│                  │    │     U-Net Decoder      │                    │
│                  └───►│  (Skip Connections)    │◄───────────────┘   │
│                       └────────────┬───────────┘                    │
│                                    │                                │
│                          ┌─────────▼─────────┐                      │
│                          │  Segmentation Map │                      │
│                          │     (224×224)     │                      │
│                          └───────────────────┘                      │
└─────────────────────────────────────────────────────────────────────┘
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List

from .encoder import EfficientNetEncoder, EncoderWithProjection
from .parallel_hybrid_block import ParallelHybridBlock
from .dual_swin_block import DualSwinBlock, ConvBottleneck, GlobalContextInjector
from .decoder import AFNetDecoder

# Constructor arguments that change the architecture; recorded in checkpoints so
# a variant can be rebuilt (see asympt.utils.eval3d.model_kwargs_from_checkpoint).
ABLATION_KEYS = ('skip_112_source', 'attn_28', 'attn_14', 'fusion', 'use_gcv', 'encoder_name')


class AsymPT(nn.Module):
    """
    AsymPT: Asymmetric Parallel Transformer for Medical Image Segmentation
    
    Key innovations:
    1. Asymmetric parallelism - strategic hybrid component placement
    2. Gated fusion at optimal resolution (28×28)
    3. Pure Transformer bottleneck for global context (14×14)
    4. Multi-resolution decoder with attention gates
    
    Args:
        num_classes: Number of segmentation classes
        pretrained: Use ImageNet pretrained encoder
        encoder_channels: Channel dimensions from encoder (auto-computed if None)
        hybrid_out_channels: Output channels from hybrid block
        bottleneck_channels: Channels in transformer bottleneck
        decoder_channels: Channel progression in decoder
        use_deep_supervision: Enable deep supervision during training
        dropout_rate: Dropout rate for regularization
        skip_112_source: Where the 112×112 decoder skip comes from.
            'f1_upsample' (default, v4): bilinear upsample of the projected F1
            (56×56) followed by a 3×3 conv. 'stem': the encoder's real 112×112
            stem map (24 ch) through a 1×1 conv.
        attn_28: If False (ablation), the 28×28 hybrid block has no Swin
            branch and no fusion; it is the CNN branch alone.
        fusion: How the two 28×28 branches are fused: 'gate' (default, gated
            fusion) or 'concat' (plain concatenation + 1×1 conv, no gate).
            'concat' requires attn_28=True.
        attn_14: If False (ablation), the 14×14 bottleneck is a ConvBottleneck
            (residual 3×3 convolutions, similar size) instead of the Swin
            Transformer. It is still stored as ``swin_bottleneck``.
        use_gcv: If False (ablation), the Global Context Vector is dropped from
            both uses: no injector on the bottleneck and no GCV gating in the
            decoder.
    """
    
    def __init__(
        self,
        num_classes: int = 9,
        pretrained: bool = True,
        encoder_channels: Optional[Dict[str, int]] = None,
        hybrid_out_channels: int = 128,
        bottleneck_channels: int = 256,
        decoder_channels: Optional[List[int]] = None,
        use_deep_supervision: bool = True,
        dropout_rate: float = 0.1,
        img_size: int = 224,
        swin_num_blocks: int = 6,
        skip_112_source: str = 'f1_upsample',
        attn_28: bool = True,
        fusion: str = 'gate',
        attn_14: bool = True,
        use_gcv: bool = True,
        encoder_name: str = 'efficientnet_b3'
    ):
        super().__init__()
        
        if skip_112_source not in ('f1_upsample', 'stem'):
            raise ValueError(
                f"skip_112_source must be 'f1_upsample' or 'stem', got {skip_112_source!r}"
            )
        self.skip_112_source = skip_112_source
        if fusion not in ('gate', 'concat'):
            raise ValueError(f"fusion must be 'gate' or 'concat', got {fusion!r}")
        if not attn_28 and fusion == 'concat':
            raise ValueError("fusion='concat' needs attn_28=True: with no Transformer branch there is nothing to fuse")
        self.attn_28 = attn_28
        self.fusion = fusion
        self.attn_14 = bool(attn_14)
        self.use_gcv = bool(use_gcv)
        self.num_classes = num_classes
        self.use_deep_supervision = use_deep_supervision
        self.img_size = img_size
        
        # Default decoder channels
        if decoder_channels is None:
            decoder_channels = [256, 128, 64, 32]
        
        # ========================================
        # Stage 1: EfficientNet-B3 Encoder
        # ========================================
        self.encoder_name = encoder_name
        self.encoder = EfficientNetEncoder(
            pretrained=pretrained,
            model_name=encoder_name,
            stem=(skip_112_source == 'stem'),
        )
        
        # Get actual encoder output channels
        enc_ch = self.encoder.get_output_channels()
        if encoder_channels is None:
            encoder_channels = enc_ch
        
        # Store channel info
        self.encoder_channels = encoder_channels
        
        # Feature projection to standardize channels
        self.proj_f1 = nn.Sequential(
            nn.Conv2d(enc_ch['f1'], 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True)
        )
        
        self.proj_f2 = nn.Sequential(
            nn.Conv2d(enc_ch['f2'], hybrid_out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hybrid_out_channels),
            nn.SiLU(inplace=True)
        )
        
        self.proj_f3 = nn.Sequential(
            nn.Conv2d(enc_ch['f3'], bottleneck_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(bottleneck_channels),
            nn.SiLU(inplace=True)
        )
        
        # Project F4 (7×7) — was previously unused entirely
        self.proj_f4 = nn.Sequential(
            nn.Conv2d(enc_ch['f4'], bottleneck_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(bottleneck_channels),
            nn.SiLU(inplace=True)
        )
        
        # Fuse F4 context into F3 before the Swin bottleneck
        # F4 (7×7) is upsampled to 14×14 and added to F3 via a gated residual
        self.f4_upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(bottleneck_channels, bottleneck_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(bottleneck_channels),
            nn.SiLU(inplace=True)
        )
        self.f4_gate = nn.Sequential(
            nn.Linear(bottleneck_channels * 2, bottleneck_channels),
            nn.Sigmoid()
        )
        
        # Skip projection for 112×112 level
        if skip_112_source == 'stem':
            # Real 112×112 map from the encoder stem (24 ch → 32 ch)
            self.skip_112_proj = nn.Sequential(
                nn.Conv2d(enc_ch['f0'], 32, kernel_size=1, bias=False),
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True)
            )
        else:
            # bilinear-upsample F1(56×56,64ch) → (112×112,32ch)
            self.skip_112_proj = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True)
            )
        
        # ========================================
        # Stage 2: Parallel Hybrid Block (28×28)
        # ========================================
        # This is the core innovation - CNN + Transformer at optimal resolution
        hybrid_img_size = img_size // 8  # 224->28, 384->48
        self.hybrid_block = ParallelHybridBlock(
            in_channels=hybrid_out_channels,
            out_channels=hybrid_out_channels,
            img_size=hybrid_img_size,
            num_heads=4,
            window_size=7,
            cnn_blocks=2,
            trans_blocks=2,
            use_transformer=attn_28,
            gated=(fusion == 'gate')
        )
        
        # ========================================
        # Stage 3: Dual Swin Block (14×14)
        # ========================================
        # Pure Transformer for maximum global reasoning
        bottleneck_res = img_size // 16  # 224->14, 384->24
        if self.attn_14:
            self.swin_bottleneck = DualSwinBlock(
                dim=bottleneck_channels,
                input_resolution=(bottleneck_res, bottleneck_res),
                num_heads=8,
                window_size=7,
                num_blocks=swin_num_blocks,
                output_gcv=self.use_gcv,
                drop_path=0.15  # Increased from 0.1 for regularization
            )
        else:
            self.swin_bottleneck = ConvBottleneck(
                bottleneck_channels, 4, output_gcv=self.use_gcv
            )

        # Global context injection for decoder guidance
        if self.use_gcv:
            self.gcv_injector = GlobalContextInjector(
                feature_dim=bottleneck_channels,
                gcv_dim=bottleneck_channels,
                method='scale'
            )

        # ========================================
        # Stage 4: U-Net Decoder
        # ========================================
        self.decoder = AFNetDecoder(
            encoder_channels={'f1': 64},  # Only f1 is used as skip at 56×56
            hybrid_channels=hybrid_out_channels,
            bottleneck_channels=bottleneck_channels,
            decoder_channels=decoder_channels,
            num_classes=num_classes,
            use_attention=True,
            gcv_dim=bottleneck_channels if self.use_gcv else None,
            skip_112_channels=32  # NEW: skip at 112×112 from upsampled F1
        )
        
        # Dropout for regularization
        self.dropout = nn.Dropout2d(dropout_rate)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights for non-pretrained layers.

        The encoder is skipped: it keeps its ImageNet weights (pretrained=True)
        or timm's own initialisation (pretrained=False). Re-initialising it here
        would overwrite the pretrained conv/BN weights while leaving the
        ImageNet BN running statistics in place.
        """
        encoder_modules = {id(m) for m in self.encoder.modules()}
        for m in self.modules():
            if id(m) in encoder_modules:
                continue
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(
        self, 
        x: torch.Tensor,
        return_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        outputs = {}
        encoder_features = self.encoder(x)
        f1 = self.proj_f1(encoder_features['f1'])
        f2 = self.proj_f2(encoder_features['f2'])
        f3 = self.proj_f3(encoder_features['f3'])
        f4 = self.proj_f4(encoder_features['f4'])
        
        # Fuse F4 context into F3 via gated residual
        f4_up = self.f4_upsample(f4)  # ~7×7 → ~14×14
        # Ensure f4_up matches f3's spatial dims (odd input sizes round differently)
        if f4_up.shape[2:] != f3.shape[2:]:
            f4_up = F.interpolate(f4_up, size=f3.shape[2:], mode='bilinear', align_corners=False)
        # Compute gate from concatenated global descriptors
        f3_pool = torch.mean(f3, dim=[2, 3])  # [B, C]
        f4_pool = torch.mean(f4_up, dim=[2, 3])  # [B, C]
        gate = self.f4_gate(torch.cat([f3_pool, f4_pool], dim=1))  # [B, C]
        gate = gate.unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        f3 = f3 + gate * f4_up  # Gated residual fusion
        
        hybrid_out, cnn_feat, trans_feat = self.hybrid_block(f2)
        hybrid_out = self.dropout(hybrid_out)
        bottleneck_out, gcv = self.swin_bottleneck(f3)
        if self.use_gcv:
            bottleneck_enhanced = self.gcv_injector(bottleneck_out, gcv)
        else:
            bottleneck_enhanced = bottleneck_out
        bottleneck_enhanced = self.dropout(bottleneck_enhanced)
        
        # Create 112×112 skip
        if self.skip_112_source == 'stem':
            skip_112 = self.skip_112_proj(encoder_features['f0'])  # 112×112,24ch → 32ch
        else:
            skip_112 = self.skip_112_proj(f1)  # 56×56,64ch → 112×112,32ch
        
        decoder_outputs = self.decoder(
            bottleneck_features=bottleneck_enhanced,
            skip_hybrid=hybrid_out,
            skip_encoder=f1,
            gcv=gcv,
            skip_112=skip_112,
            return_deep_supervision=self.use_deep_supervision and self.training
        )
        outputs['seg'] = decoder_outputs['seg']
        if self.use_deep_supervision and self.training:
            outputs['ds1'] = decoder_outputs.get('ds1')
            outputs['ds2'] = decoder_outputs.get('ds2')
        if return_features:
            outputs['encoder_f1'] = f1
            outputs['encoder_f2'] = f2
            outputs['encoder_f3'] = f3
            outputs['encoder_f4'] = f4
            outputs['hybrid_out'] = hybrid_out
            outputs['cnn_feat'] = cnn_feat
            outputs['trans_feat'] = trans_feat
            outputs['bottleneck'] = bottleneck_enhanced
            outputs['gcv'] = gcv
        return outputs
    
    def get_parameter_groups(
        self, 
        base_lr: float = 1e-4,
        encoder_lr_scale: float = 0.1
    ) -> List[Dict]:
        encoder_params = list(self.encoder.parameters())
        encoder_param_ids = set(id(p) for p in encoder_params)
        other_params = [
            p for p in self.parameters() 
            if id(p) not in encoder_param_ids
        ]
        return [
            {'params': encoder_params, 'lr': base_lr * encoder_lr_scale},
            {'params': other_params, 'lr': base_lr}
        ]


class AsymPTClassifier(AsymPT):
    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout_rate: float = 0.3
    ):
        super().__init__(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout_rate=dropout_rate
        )
        self.decoder = None
        # Input is already pooled and flattened in forward(): [B, 256 + 128]
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(256 + 128, 512),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        encoder_features = self.encoder(x)
        f2 = self.proj_f2(encoder_features['f2'])
        f3 = self.proj_f3(encoder_features['f3'])
        hybrid_out, _, _ = self.hybrid_block(f2)
        bottleneck_out, gcv = self.swin_bottleneck(f3)
        hybrid_pooled = F.adaptive_avg_pool2d(hybrid_out, 1).flatten(1)
        bottleneck_pooled = F.adaptive_avg_pool2d(bottleneck_out, 1).flatten(1)
        combined = torch.cat([bottleneck_pooled, hybrid_pooled], dim=1)
        logits = self.classifier(combined)
        return {'logits': logits, 'gcv': gcv}


class ParamCountDict(dict):
    """Dictionary of parameter counts that also compares equal to total parameter count (int)."""
    def __eq__(self, other):
        if isinstance(other, int):
            return self.get('total', 0) == other
        return super().__eq__(other)
    def __int__(self):
        return self.get('total', 0)

def count_parameters(model: nn.Module) -> ParamCountDict:
    param_counts = ParamCountDict()
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_counts['total'] = total
    param_counts['trainable'] = trainable
    if hasattr(model, 'encoder') and isinstance(model.encoder, nn.Module):
        param_counts['encoder'] = sum(p.numel() for p in model.encoder.parameters())
    if hasattr(model, 'hybrid_block') and isinstance(model.hybrid_block, nn.Module):
        param_counts['hybrid_block'] = sum(p.numel() for p in model.hybrid_block.parameters())
    if hasattr(model, 'swin_bottleneck') and isinstance(model.swin_bottleneck, nn.Module):
        param_counts['swin_bottleneck'] = sum(p.numel() for p in model.swin_bottleneck.parameters())
    if hasattr(model, 'decoder') and model.decoder is not None and isinstance(model.decoder, nn.Module):
        param_counts['decoder'] = sum(p.numel() for p in model.decoder.parameters())
    return param_counts


if __name__ == "__main__":
    print("="*60)
    print("Testing AsymPT Complete Architecture")
    print("="*60)
    model = AsymPT(num_classes=9, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    # Training mode forward pass
    model.train()
    outputs_train = model(x, return_features=True)
    print("\nTraining mode outputs:")
    for name, out in outputs_train.items():
        if out is not None:
            if isinstance(out, torch.Tensor):
                print(f"  {name}: {out.shape}")
            else:
                print(f"  {name}: {type(out)}")
    model.eval()
    with torch.no_grad():
        outputs_eval = model(x)
    print("\nEvaluation mode outputs:")
    for name, out in outputs_eval.items():
        if out is not None:
            print(f"  {name}: {out.shape}")
    print("\n" + "="*60)
    print("Parameter Counts")
    print("="*60)
    param_counts = count_parameters(model)
    for name, count in param_counts.items():
        print(f"  {name}: {count:,}")
    print("\n" + "="*60)
    print("Memory Estimate")
    print("="*60)
    total_params = param_counts['total']
    param_memory_mb = total_params * 4 / (1024 ** 2)
    print(f"  Parameter memory: {param_memory_mb:.1f} MB")
    print("\n" + "="*60)
    print("Testing AsymPT Classifier Variant")
    print("="*60)
    classifier = AsymPTClassifier(num_classes=10, pretrained=False)
    classifier.eval()
    with torch.no_grad():
        cls_outputs = classifier(x)
    print(f"  Classification logits: {cls_outputs['logits'].shape}")
    print(f"  Classifier parameters: {sum(p.numel() for p in classifier.parameters()):,}")
