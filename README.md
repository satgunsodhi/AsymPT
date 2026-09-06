# AsymPT — Asymmetric Parallel Transformer

**AsymPT** is a hybrid CNN-Transformer architecture for **medical image segmentation**, designed around the principle of *Asymmetric Parallelism* — strategically placing transformer components only where they provide the most benefit, and CNN components where efficiency matters most.

Benchmarked on the **Synapse Multi-Organ Segmentation** dataset (9 classes), AsymPT achieves state-of-the-art Dice scores with significantly fewer FLOPs than full-transformer alternatives like TransUNet.

> **Latest Stable Run (v6 Protocol):** Mean Dice **88.44%** on the Synapse validation set — best checkpoint from epoch 128 (trained through epoch 178 on a single NVIDIA Tesla T4).

---

## Authors

- **Satgun Singh Sodhi**

---

## Architecture

AsymPT processes input images (224×224) through a staged hybrid pipeline:

| Resolution | Component | Type | Rationale |
|---|---|---|---|
| 224×224 → 56×56 | EfficientNet-B3 (Blocks 0–1) | Pure CNN | Transformers are too expensive at high resolution |
| 56×56 | EfficientNet-B3 (Blocks 2–3) | Pure CNN | Continues efficient feature extraction |
| 28×28 | **Parallel Hybrid Block** | CNN + Transformer | Sweet spot: global context without excessive compute |
| 14×14 | Dual-Swin Block (6 blocks) | Pure Transformer | Maximize global reasoning at bottleneck resolution |
| 14 → 224 | U-Net Decoder | Mixed | Multi-scale upsampling with skip connections |

### Key Components

- **EfficientNet-B3 Encoder** — pretrained CNN backbone for low-level feature extraction
- **$F_4 \to F_3$ Context Fusion** — deepest semantic features ($7\times 7$) upsampled and gated into $F_3$ before the bottleneck
- **Parallel Hybrid Block** — runs CNN and Transformer branches in parallel, fused via a **Gated Fusion** module using learnable channel-wise attention
- **Dual-Swin Block** — 6 stacked Swin Transformer blocks at the bottleneck for global context modelling and GCV generation
- **U-Net Decoder** — multi-scale upsampling with attention-gated skip connections (including direct $112\times 112$ skip from $F_1$)
- **Deep Supervision** — auxiliary outputs at intermediate decoder levels (weights: 1.0 / 0.4 / 0.2)

---

## Performance

### Comparison with SOTA

| Model | Mean Dice | HD95 (mm) | Parameters | FLOPs | Memory |
|---|---|---|---|---|---|
| U-Net | 76.85% | 39.70 | 31M | 58B | 6 GB |
| TransUNet | 77.48% | 31.69 | 105M | 106B | 12 GB |
| Swin-UNet | 79.13% | 21.55 | 27M | 5.9B | 4 GB |
| **AsymPT (v3)** | 87.88% | — | ~17.7M | 28B | ~8 GB |
| **AsymPT (v6 - Latest Run)** | **88.44%** | — | **~18.5M** | **28B** | **~8 GB** |

AsymPT targets the best efficiency-performance tradeoff: higher Dice than Swin-UNet and TransUNet at far lower FLOPs and parameter footprints.

### Latest Stable Run — Synapse Validation (v6 Run)

**Hardware:** NVIDIA Tesla T4 (single GPU, Kaggle)  
**Training:** 178 epochs (early stopped, patience=50; best checkpoint epoch 128) · batch size 12  
**Config:** `lr=3e-4`, `encoder_lr_scale=0.1`, `warmup_epochs=15`, single-cycle cosine annealing (`eta_min=1e-5`), AMP, EMA ($\beta=0.999$), soft sqrt class frequency weighting (`[0.7, 2.0]`), Boundary Loss ($w=0.5$).

| Organ | Dice Score (v6 Run) | Previous v3 Score | Delta |
|---|---|---|---|
| Background | 99.51% | 99.45% | +0.06 pp |
| Spleen | 87.18% | 87.59% | -0.41 pp |
| Right Kidney | 92.06% | 92.02% | +0.04 pp |
| Left Kidney | 89.95% | 89.63% | +0.32 pp |
| Gallbladder | 90.35% | 88.90% | **+1.45 pp** |
| Esophagus | 88.11% | 88.07% | +0.04 pp |
| Liver | 85.32% | 83.93% | **+1.39 pp** |
| Stomach | 88.91% | 88.04% | **+0.87 pp** |
| Aorta | 85.61% | 84.87% | **+0.74 pp** |
| **Mean (excl. bg)** | **88.44%** | **87.88%** | **+0.56 pp** |

> Best checkpoint: `best_model_epoch_128.pth` — Val Mean Dice: **0.8844 (88.44%)**

---

## Project Structure

```
AsymPT/
├── AGENTS.md                   # Strict academic research evaluation constraints (No TTA rule)
├── AsymPT_Workflow.ipynb       # End-to-end Kaggle training & benchmark workflow notebook
├── Demo_Segmentation.ipynb     # Interactive demonstration notebook
├── configs/
│   └── config.yaml             # Training hyperparameters
├── docs/                       # Comprehensive documentation suite
│   ├── README.md               # Documentation hub & table of contents
│   ├── ARCHITECTURE.md         # In-depth architectural specification
│   ├── DATASET_AND_AUGMENTATION.md # Synapse data, RAM caching, and augmentations
│   ├── LOSSES_AND_TRAINING.md  # Loss formulation, optimizer, and training loop
│   ├── EVALUATION_AND_BENCHMARKS.md # Evaluation protocols and benchmark results
│   ├── API_REFERENCE.md        # Complete symbol-by-symbol code reference
│   └── TECHNICAL_DIARY.md      # Chronological engineering diary (Phases 1–7)
├── models/
│   ├── __init__.py
│   ├── asympt.py                 # Full model definition + get_parameter_groups()
│   ├── parallel_hybrid_block.py  # Core CNN-Transformer parallel block + Gated Fusion
│   ├── dual_swin_block.py        # Swin Transformer bottleneck (6 blocks) + GCV
│   ├── decoder.py                # AFNetDecoder with attention gates & multi-skips
│   └── encoder.py                # EfficientNet-B3 encoder wrapper
├── datasets/
│   ├── __init__.py
│   └── synapse.py                # SynapseDataset + CachedSynapseDataset + DataModule
├── utils/
│   ├── __init__.py
│   ├── augmentation.py           # Elastic deformation, scale-crop, cutout
│   ├── ema.py                    # Exponential Moving Average model wrapper
│   ├── losses.py                 # CombinedLoss (Dice + CE + Focal + Boundary) + DeepSupervision
│   ├── metrics.py                # Dice, HD95 (per-class + mean)
│   ├── tta.py                    # Test-Time Augmentation utilities
│   └── visualization.py          # Organ-colored overlays, error maps, per-slice metrics
├── train.py                      # Full training pipeline with AMP, EMA, early stopping
├── evaluate.py                   # Evaluation with per-class and per-sample metrics
├── inference.py                  # Inference on NIfTI, PNG, NPY, NPZ images
├── test_model.py                 # Model unit tests
├── requirements.txt
├── setup.py
└── README.md
```

---

## Installation

```bash
git clone https://github.com/satgunsodhi/AsymPT.git
cd AsymPT
pip install -r requirements.txt
```

For NIfTI medical image support:
```bash
pip install nibabel
```

---

## Usage

### Training

```bash
# Using config file
python train.py --config configs/config.yaml

# With CLI overrides
python train.py \
  --data_dir /path/to/synapse \
  --epochs 350 \
  --batch_size 12 \
  --lr 3e-4 \
  --encoder_lr_scale 0.1 \
  --weight_decay 1e-4 \
  --dice_weight 1.5 \
  --ce_weight 1.0 \
  --focal_weight 0.3 \
  --boundary_weight 0.5 \
  --label_smoothing 0.05 \
  --patience 50 \
  --deep_supervision \
  --amp
```

### Evaluation

```bash
python evaluate.py \
  --checkpoint outputs/run_YYYYMMDD_HHMMSS/best_model.pth \
  --data_dir /path/to/synapse \
  --split test \
  --use_ema \
  --save_predictions
```

Outputs:
- `per_sample_results.csv` — per-image Dice and HD95 for every class
- `overall_metrics.txt` — mean Dice, mean HD95, per-class breakdown
- `predictions/` — visualizations (if `--save_predictions`)

### Demonstration

An interactive demonstration of the model's capabilities is available in `Demo_Segmentation.ipynb`. This notebook loads pre-trained model weights, runs inference on sample data, and comprehensively visualizes multi-organ segmentation results along with overlays and per-slice metrics.

The full end-to-end training workflow, including the latest stable v6 run configuration and cloud artifact synchronization, is documented in `AsymPT_Workflow.ipynb`.

### Inference

```bash
# Single NIfTI image
python inference.py \
  --checkpoint outputs/best_model.pth \
  --image /path/to/scan.nii.gz \
  --save_overlay

# Batch directory
python inference.py \
  --checkpoint outputs/best_model.pth \
  --input_dir /path/to/images/ \
  --output_dir ./results \
  --save_mask
```

Supported input formats: `.nii`, `.nii.gz`, `.png`, `.jpg`, `.npy`, `.npz`

---

## Loss Functions

AsymPT uses a **Combined Multi-Loss** formulated as:

$$\mathcal{L}_{\text{total}} = w_{\text{dice}} \mathcal{L}_{\text{Dice}} + w_{\text{ce}} \mathcal{L}_{\text{CE}}(\alpha_{\text{ls}}) + w_{\text{focal}} \mathcal{L}_{\text{Focal}} + w_{\text{boundary}} \cdot s(t) \cdot \mathcal{L}_{\text{Boundary}}$$

With deep supervision enabled, the final objective is:

$$\mathcal{L}_{\text{DS}} = 1.0 \cdot \mathcal{L}_{\text{main}} + 0.4 \cdot \mathcal{L}_{\text{aux1}} + 0.2 \cdot \mathcal{L}_{\text{aux2}}$$

**Recommended weights (from v6 stable run):**
- `dice_weight = 1.5`
- `ce_weight = 1.0`
- `label_smoothing = 0.05`
- `focal_weight = 0.3`
- `boundary_weight = 0.5` (linearly ramped from epoch 10 to 60)

---

## Recommended Hyperparameters

Based on the latest v6 stable run (**88.44% Mean Dice**):

| Hyperparameter | Value | Notes |
|---|---|---|
| `lr` | `3e-4` | AdamW base LR for non-encoder params |
| `encoder_lr_scale` | `0.1` | Encoder gets 3e-5 for balanced feature adaptation |
| `weight_decay` | `1e-4` | Weight decay for AdamW |
| `batch_size` | `12` | Single T4 GPU (16 GB VRAM) |
| `epochs` | `350` | Full single-cycle budget |
| `patience` | `50` | Early stopping patience |
| `warmup_epochs` | `15` | Linear ramp 1% → 100% of LR |
| `lr_eta_min` | `1e-5` | LR floor preventing low-LR stagnation |
| `swin_num_blocks` | `6` | Deeper Swin bottleneck (~18.5M parameters) |
| `dice_weight` | `1.5` | Soft Dice overlap weight |
| `ce_weight` | `1.0` | Cross-Entropy weight |
| `label_smoothing` | `0.05` | Label smoothing parameter |
| `focal_weight` | `0.3` | Hard negative focal weight |
| `boundary_weight` | `0.5` | Distance-transform boundary loss (warmup epochs 10–60) |
| `class_weights` | `[0.7, 2.0]` | Soft square-root frequency weighting |
| `ema_decay` | `0.999` | Exponential moving average shadow weights |
| `amp` | `True` | Mixed precision (~2× speedup) |
| `grad_clip` | `1.0` | Gradient clipping max norm |

---

## References

1. Chen, J., et al. (2021). *TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation*. [arXiv:2102.04306](https://arxiv.org/abs/2102.04306)
2. Liu, Z., et al. (2021). *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*. ICCV 2021. [arXiv:2103.14030](https://arxiv.org/abs/2103.14030)
3. Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML 2019. [arXiv:1905.11946](https://arxiv.org/abs/1905.11946)
4. Kervadec, H., et al. (2019). *Boundary loss for highly unbalanced segmentation*. MIDL 2019. [arXiv:1812.07032](https://arxiv.org/abs/1812.07032)
5. Cao, H., et al. (2021). *Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation*. [arXiv:2105.05537](https://arxiv.org/abs/2105.05537)

---

## License

MIT License © 2026 Satgun Singh Sodhi
