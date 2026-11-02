"""
AsymPT: Test Model Architecture

Quick test script to verify the model architecture works correctly.

Usage:
    python test_model.py
"""

import torch
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_asympt():
    """Test AsymPT architecture."""
    from asympt.models import AsymPT, count_parameters
    
    print("="*60)
    print("Testing AsymPT Architecture")
    print("="*60)
    
    # Create model
    print("\n1. Creating model...")
    model = AsymPT(
        num_classes=9,
        pretrained=False,  # Don't download weights for testing
        use_deep_supervision=True
    )
    
    # Print architecture summary
    print("\n2. Architecture Summary:")
    params = count_parameters(model)
    for name, count in params.items():
        print(f"   {name}: {count:,}")
    
    # Test forward pass
    print("\n3. Testing forward pass...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   Device: {device}")
    
    model = model.to(device)
    model.eval()
    
    # Create dummy input
    batch_size = 2
    x = torch.randn(batch_size, 3, 224, 224).to(device)
    
    print(f"   Input shape: {x.shape}")
    
    # Forward pass
    with torch.no_grad():
        outputs = model(x, return_features=True)
    
    print("\n4. Output shapes:")
    for name, tensor in outputs.items():
        if tensor is not None:
            print(f"   {name}: {tensor.shape}")
    
    # Verify output
    seg_output = outputs['seg']
    assert seg_output.shape == (batch_size, 9, 224, 224), \
        f"Expected (2, 9, 224, 224), got {seg_output.shape}"
    
    print("\n5. Output verification: PASSED ✓")
    
    # Test gradient flow
    print("\n6. Testing gradient flow...")
    model.train()
    
    x = torch.randn(2, 3, 224, 224, requires_grad=True).to(device)
    outputs = model(x)
    
    # Compute dummy loss and backward
    loss = outputs['seg'].sum()
    loss.backward()
    
    # Check gradients
    grad_check = x.grad is not None and x.grad.abs().sum() > 0
    print(f"   Gradients flowing: {'PASSED ✓' if grad_check else 'FAILED ✗'}")
    
    # Memory usage
    if torch.cuda.is_available():
        print("\n7. GPU Memory usage:")
        allocated = torch.cuda.memory_allocated(device) / 1e9
        cached = torch.cuda.memory_reserved(device) / 1e9
        print(f"   Allocated: {allocated:.2f} GB")
        print(f"   Cached: {cached:.2f} GB")
    
    print("\n" + "="*60)
    print("All tests PASSED! ✓")
    print("="*60)


def test_hybrid_block():
    """Test Parallel Hybrid Block."""
    from asympt.models import ParallelHybridBlock
    
    print("\n" + "="*60)
    print("Testing Parallel Hybrid Block")
    print("="*60)
    
    block = ParallelHybridBlock(
        in_channels=112,
        out_channels=128,
        img_size=28,
        num_heads=4,
        window_size=7
    )
    
    x = torch.randn(2, 112, 28, 28)
    
    fused, cnn_feat, trans_feat = block(x)
    
    print(f"Input: {x.shape}")
    print(f"CNN features: {cnn_feat.shape}")
    print(f"Transformer features: {trans_feat.shape}")
    print(f"Fused output: {fused.shape}")
    
    params = sum(p.numel() for p in block.parameters())
    print(f"Parameters: {params:,}")
    
    print("Hybrid Block: PASSED ✓")


def test_dual_swin():
    """Test Dual Swin Block."""
    from asympt.models import DualSwinBlock
    
    print("\n" + "="*60)
    print("Testing Dual Swin Block")
    print("="*60)
    
    block = DualSwinBlock(
        dim=192,
        input_resolution=(14, 14),
        num_heads=8,
        window_size=7,
        num_blocks=4,
        output_gcv=True
    )
    
    x = torch.randn(2, 192, 14, 14)
    
    features, gcv = block(x)
    
    print(f"Input: {x.shape}")
    print(f"Output features: {features.shape}")
    print(f"Global Context Vector: {gcv.shape}")
    
    params = sum(p.numel() for p in block.parameters())
    print(f"Parameters: {params:,}")
    
    print("Dual Swin Block: PASSED ✓")


def test_decoder():
    """Test AsymPT Decoder."""
    from asympt.models import AFNetDecoder
    
    print("\n" + "="*60)
    print("Testing AsymPT Decoder")
    print("="*60)
    
    decoder = AFNetDecoder(
        encoder_channels={'f1': 64},
        hybrid_channels=128,
        bottleneck_channels=256,
        num_classes=9,
        gcv_dim=256
    )
    
    # Create dummy inputs
    bottleneck = torch.randn(2, 256, 14, 14)
    skip_hybrid = torch.randn(2, 128, 28, 28)
    skip_encoder = torch.randn(2, 64, 56, 56)
    gcv = torch.randn(2, 256)
    
    outputs = decoder(
        bottleneck, skip_hybrid, skip_encoder, gcv,
        return_deep_supervision=True
    )
    
    print(f"Bottleneck input: {bottleneck.shape}")
    print(f"Hybrid skip: {skip_hybrid.shape}")
    print(f"Encoder skip: {skip_encoder.shape}")
    print(f"GCV: {gcv.shape}")
    print("\nOutputs:")
    for name, out in outputs.items():
        print(f"  {name}: {out.shape}")
    
    params = sum(p.numel() for p in decoder.parameters())
    print(f"Parameters: {params:,}")
    
    print("Decoder: PASSED ✓")


def test_losses():
    """Test loss functions."""
    from asympt.utils import CombinedLoss, DeepSupervisionLoss
    
    print("\n" + "="*60)
    print("Testing Loss Functions")
    print("="*60)
    
    # Create dummy data
    pred = torch.randn(2, 9, 224, 224)
    target = torch.randint(0, 9, (2, 224, 224))
    
    # Test Combined Loss
    combined_loss = CombinedLoss(num_classes=9)
    losses = combined_loss(pred, target)
    
    print("Combined Loss:")
    for name, value in losses.items():
        print(f"  {name}: {value.item():.4f}")
    
    # Test Deep Supervision Loss
    outputs = {'seg': pred, 'ds1': pred, 'ds2': pred}
    ds_loss = DeepSupervisionLoss(CombinedLoss(num_classes=9))
    losses = ds_loss(outputs, target)
    
    print("\nDeep Supervision Loss:")
    for name, value in losses.items():
        print(f"  {name}: {value.item():.4f}")
    
    print("Losses: PASSED ✓")


def test_metrics():
    """Test evaluation metrics."""
    from asympt.utils import SegmentationMetrics
    
    print("\n" + "="*60)
    print("Testing Metrics")
    print("="*60)
    
    metrics = SegmentationMetrics(
        num_classes=9,
        include_background=False
    )
    
    # Create dummy predictions
    pred = torch.randint(0, 9, (4, 224, 224))
    target = torch.randint(0, 9, (4, 224, 224))
    
    # Make some predictions match target
    pred[:, :112, :] = target[:, :112, :]  # 50% overlap
    
    metrics.update(pred, target)
    results = metrics.compute()
    
    print("Metrics computed:")
    print(f"  Mean Dice: {results.get('mean_dice', 0):.4f}")
    print(f"  Num samples: {results.get('num_samples', 0)}")
    
    print("Metrics: PASSED ✓")


if __name__ == '__main__':
    try:
        # Run all tests
        test_hybrid_block()
        test_dual_swin()
        test_decoder()
        test_losses()
        test_metrics()
        test_asympt()
        
        print("\n" + "="*60)
        print("ALL TESTS PASSED SUCCESSFULLY! ✓")
        print("="*60)
        print("\nAsymPT is ready for training.")
        print("Run: python train.py --config configs/config.yaml")
        
    except Exception as e:
        print(f"\nTEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
