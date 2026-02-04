"""
AFNet-v3: Complete Model Architecture

Asymmetric Parallelism for Medical Image Segmentation

This is the main model class that integrates all components:
1. EfficientNet-B3 Encoder (multi-scale feature extraction)
2. Parallel Hybrid Block (28×28 - CNN + Transformer fusion)
3. Dual Swin Block (14×14 - pure Transformer bottleneck)
4. U-Net Decoder (multi-resolution upsampling with skip connections)

Architecture Flow:
┌─────────────────────────────────────────────────────────────────────┐
│                         Input Image (224×224)                       │
│                                │                                     │
│                    ┌───────────▼───────────┐                        │
│                    │  EfficientNet Encoder │                        │
│                    │   (Multi-scale CNN)   │                        │
│                    └───────────┬───────────┘                        │
│                                │                                     │
│              F1(56×56)  F2(28×28)  F3(14×14)  F4(7×7)              │
│                  │         │          │         │                   │
│                  │    ┌────▼────┐     │         │                   │
│                  │    │ Parallel │     │         │                   │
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
│                                    │                                 │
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
from .dual_swin_block import DualSwinBlock, GlobalContextInjector
from .decoder import AFNetDecoder


class AFNetV3(nn.Module):
    """
    AFNet-v3: Asymmetric Parallelism for Medical Image Segmentation
    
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
    """
    
    def __init__(
        self,
        num_classes: int = 9,
        pretrained: bool = True,
        encoder_channels: Optional[Dict[str, int]] = None,
        hybrid_out_channels: int = 128,
        bottleneck_channels: int = 256,
        decoder_channels: List[int] = None,
        use_deep_supervision: bool = True,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.use_deep_supervision = use_deep_supervision
        
        # Default decoder channels
        if decoder_channels is None:
            decoder_channels = [256, 128, 64, 32]
        
        # ========================================
        # Stage 1: EfficientNet-B3 Encoder
        # ========================================
        self.encoder = EfficientNetEncoder(pretrained=pretrained)
        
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
        
        # ========================================
        # Stage 2: Parallel Hybrid Block (28×28)
        # ========================================
        # This is the core innovation - CNN + Transformer at optimal resolution
        self.hybrid_block = ParallelHybridBlock(
            in_channels=hybrid_out_channels,
            out_channels=hybrid_out_channels,
            img_size=28,
            num_heads=4,
            window_size=7,
            cnn_blocks=2,
            trans_blocks=2
        )
        
        # ========================================
        # Stage 3: Dual Swin Block (14×14)
        # ========================================
        # Pure Transformer for maximum global reasoning
        self.swin_bottleneck = DualSwinBlock(
            dim=bottleneck_channels,
            input_resolution=(14, 14),
            num_heads=8,
            window_size=7,
            num_blocks=4,
            output_gcv=True
        )
        
        # Global context injection for decoder guidance
        self.gcv_injector = GlobalContextInjector(
            feature_dim=bottleneck_channels,
            gcv_dim=bottleneck_channels,
            method='scale'
        )
        
        # ========================================
        # Stage 4: U-Net Decoder
        # ========================================
        self.decoder = AFNetDecoder(
            encoder_channels={'f1': 64},  # Only f1 is used as skip
            hybrid_channels=hybrid_out_channels,
            bottleneck_channels=bottleneck_channels,
            decoder_channels=decoder_channels,
            num_classes=num_classes,
            use_attention=True,
            gcv_dim=bottleneck_channels
        )
        
        # Dropout for regularization
        self.dropout = nn.Dropout2d(dropout_rate)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights for non-pretrained layers."""
        for m in self.modules():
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
        """
        Forward pass through AFNet-v3.
        
        Args:
            x: Input image [B, 3, 224, 224]
            return_features: Whether to return intermediate features for analysis
            
        Returns:
            Dictionary containing:
            - 'seg': Segmentation logits [B, num_classes, 224, 224]
            - 'ds1': Deep supervision output 1 (if use_deep_supervision)
            - 'ds2': Deep supervision output 2 (if use_deep_supervision)
            - Additional features (if return_features)
        """
        outputs = {}
        
        # ========================================
        # Stage 1: Encode
        # ========================================
        encoder_features = self.encoder(x)
        
        # Project features to standard channels
        f1 = self.proj_f1(encoder_features['f1'])  # [B, 64, 56, 56]
        f2 = self.proj_f2(encoder_features['f2'])  # [B, 128, 28, 28]
        f3 = self.proj_f3(encoder_features['f3'])  # [B, 256, 14, 14]
        
        # ========================================
        # Stage 2: Hybrid Processing (28×28)
        # ========================================
        hybrid_out, cnn_feat, trans_feat = self.hybrid_block(f2)
        hybrid_out = self.dropout(hybrid_out)
        
        # ========================================
        # Stage 3: Transformer Bottleneck (14×14)
        # ========================================
        bottleneck_out, gcv = self.swin_bottleneck(f3)
        
        # Inject global context into bottleneck features
        bottleneck_enhanced = self.gcv_injector(bottleneck_out, gcv)
        bottleneck_enhanced = self.dropout(bottleneck_enhanced)
        
        # ========================================
        # Stage 4: Decode
        # ========================================
        decoder_outputs = self.decoder(
            bottleneck_features=bottleneck_enhanced,
            skip_hybrid=hybrid_out,
            skip_encoder=f1,
            gcv=gcv,
            return_deep_supervision=self.use_deep_supervision and self.training
        )
        
        outputs['seg'] = decoder_outputs['seg']
        
        # Add deep supervision outputs if training
        if self.use_deep_supervision and self.training:
            outputs['ds1'] = decoder_outputs.get('ds1')
            outputs['ds2'] = decoder_outputs.get('ds2')
        
        # Add intermediate features if requested (for visualization/analysis)
        if return_features:
            outputs['encoder_f1'] = f1
            outputs['encoder_f2'] = f2
            outputs['encoder_f3'] = f3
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
        """
        Get parameter groups with different learning rates.
        
        Encoder uses lower learning rate to preserve pretrained features.
        
        Args:
            base_lr: Base learning rate for new layers
            encoder_lr_scale: Scale factor for encoder learning rate
            
        Returns:
            List of parameter groups for optimizer
        """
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


class AFNetV3Classifier(AFNetV3):
    """
    AFNet-v3 adapted for classification tasks.
    
    Uses the same architecture but replaces the decoder with a 
    classification head operating on pooled features.
    """
    
    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout_rate: float = 0.3
    ):
        # Initialize base without full decoder
        super().__init__(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout_rate=dropout_rate
        )
        
        # Replace decoder with classification head
        self.decoder = None
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(256 + 128, 512),  # bottleneck + hybrid features
            nn.SiLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass for classification."""
        # Encode
        encoder_features = self.encoder(x)
        
        f2 = self.proj_f2(encoder_features['f2'])
        f3 = self.proj_f3(encoder_features['f3'])
        
        # Hybrid processing
        hybrid_out, _, _ = self.hybrid_block(f2)
        
        # Transformer bottleneck
        bottleneck_out, gcv = self.swin_bottleneck(f3)
        
        # Pool and concatenate
        hybrid_pooled = F.adaptive_avg_pool2d(hybrid_out, 1).flatten(1)
        bottleneck_pooled = F.adaptive_avg_pool2d(bottleneck_out, 1).flatten(1)
        
        combined = torch.cat([bottleneck_pooled, hybrid_pooled], dim=1)
        
        # Classify
        logits = self.classifier(combined)
        
        return {'logits': logits, 'gcv': gcv}


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count parameters in each component of the model."""
    param_counts = {}
    
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    param_counts['total'] = total
    param_counts['trainable'] = trainable
    
    if hasattr(model, 'encoder'):
        param_counts['encoder'] = sum(p.numel() for p in model.encoder.parameters())
    if hasattr(model, 'hybrid_block'):
        param_counts['hybrid_block'] = sum(p.numel() for p in model.hybrid_block.parameters())
    if hasattr(model, 'swin_bottleneck'):
        param_counts['swin_bottleneck'] = sum(p.numel() for p in model.swin_bottleneck.parameters())
    if hasattr(model, 'decoder') and model.decoder is not None:
        param_counts['decoder'] = sum(p.numel() for p in model.decoder.parameters())
    
    return param_counts


if __name__ == "__main__":
    print("="*60)
    print("Testing AFNet-v3 Complete Architecture")
    print("="*60)
    
    # Create model
    model = AFNetV3(num_classes=9, pretrained=False)
    
    # Test input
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
    
    # Eval mode forward pass
    model.eval()
    with torch.no_grad():
        outputs_eval = model(x)
    
    print("\nEvaluation mode outputs:")
    for name, out in outputs_eval.items():
        if out is not None:
            print(f"  {name}: {out.shape}")
    
    # Parameter counts
    print("\n" + "="*60)
    print("Parameter Counts")
    print("="*60)
    
    param_counts = count_parameters(model)
    for name, count in param_counts.items():
        print(f"  {name}: {count:,}")
    
    # Memory estimate (approximate)
    print("\n" + "="*60)
    print("Memory Estimate")
    print("="*60)
    
    total_params = param_counts['total']
    param_memory_mb = total_params * 4 / (1024 ** 2)  # 4 bytes per float32
    print(f"  Parameter memory: {param_memory_mb:.1f} MB")
    
    # Test classifier variant
    print("\n" + "="*60)
    print("Testing AFNet-v3 Classifier Variant")
    print("="*60)
    
    classifier = AFNetV3Classifier(num_classes=10, pretrained=False)
    classifier.eval()
    
    with torch.no_grad():
        cls_outputs = classifier(x)
    
    print(f"  Classification logits: {cls_outputs['logits'].shape}")
    print(f"  Classifier parameters: {sum(p.numel() for p in classifier.parameters()):,}")
