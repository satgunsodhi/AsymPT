# AFNet-v3: Asymmetric Parallelism for Medical Image Segmentation

A hybrid CNN-Transformer architecture implementing **Asymmetric Parallelism** for medical image segmentation tasks.

## Architecture Overview

AFNet-v3 strategically places hybrid components where most beneficial:

| Resolution | Component | Type | Rationale |
|------------|-----------|------|-----------|
| 224×224 → 56×56 | EfficientNet-B3 (Blocks 0-1) | Pure CNN | Transformers too expensive at high resolution |
| 56×56 | EfficientNet-B3 (Blocks 2-3) | Pure CNN | Continue efficient feature extraction |
| 28×28 | **Parallel Hybrid Block** | Hybrid | Sweet spot: Balance efficiency and global context |
| 14×14 | Dual-Swin Block | Pure Transformer | Maximize global reasoning at low resolution |
| 14→224 | U-Net Decoder | Mixed | Multi-scale upsampling with skip connections |

## Key Features

- **Asymmetric Parallelism**: Strategic hybrid component placement
- **Gated Fusion**: Learnable channel-wise attention for CNN-Transformer feature fusion
- **Multi-Scale Decoder**: U-Net style decoder with skip connections
- **Memory Efficient**: ~8GB VRAM for batch size 8

## Expected Performance

| Model | Dice Score | HD95 (mm) | Parameters | FLOPs | Memory |
|-------|------------|-----------|------------|-------|--------|
| U-Net | 76.85% | 39.70 | 31M | 58B | 6GB |
| TransUNet | 77.48% | 31.69 | 105M | 106B | 12GB |
| Swin-UNet | 79.13% | 21.55 | 27M | 5.9B | 4GB |
| **AFNet-v3** | **80-82%** | **18-23** | **35-40M** | **28B** | **~8GB** |

## Installation

```bash
pip install -r requirements.txt
```

## Project Structure

```
AFNet-v3/
├── configs/
│   └── config.yaml          # Training configuration
├── models/
│   ├── __init__.py
│   ├── afnet_v3.py          # Main model architecture
│   ├── parallel_hybrid_block.py  # Core hybrid component
│   ├── dual_swin_block.py   # Transformer bottleneck
│   ├── decoder.py           # U-Net style decoder
│   └── encoder.py           # EfficientNet encoder
├── datasets/
│   ├── __init__.py
│   └── synapse.py           # Synapse Multi-Organ dataset
├── utils/
│   ├── __init__.py
│   ├── metrics.py           # Dice, HD95 metrics
│   ├── losses.py            # Combined loss functions
│   └── visualization.py     # Attention visualization
├── train.py                 # Training script
├── evaluate.py              # Evaluation script
├── inference.py             # Inference script
├── requirements.txt
└── README.md
```

## Usage

### Training

```bash
python train.py --config configs/config.yaml
```

### Evaluation

```bash
python evaluate.py --checkpoint checkpoints/best_model.pth --data_path /path/to/synapse
```

### Inference

```bash
python inference.py --checkpoint checkpoints/best_model.pth --image /path/to/image.nii.gz
```

## References

1. Chen, J., et al. (2021). TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation. arXiv:2102.04306.
2. Liu, Z., et al. (2021). Swin Transformer: Hierarchical Vision Transformer using Shifted Windows. ICCV 2021.
3. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML 2019.
4. Zhou, Z., et al. (2019). UNet++: Redesigning Skip Connections to Exploit Multiscale Features. IEEE TMI.

## License

MIT License
