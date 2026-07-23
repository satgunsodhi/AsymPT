# AsymPT — Asymmetric Parallel Transformer

**AsymPT** is a hybrid CNN-Transformer architecture for **medical image segmentation**, designed around the principle of *Asymmetric Parallelism* — strategically placing transformer components only where they provide the most benefit, and CNN components where efficiency matters most.

Benchmarked on the **Synapse Multi-Organ Segmentation** dataset (9 classes), AsymPT achieves state-of-the-art Dice scores with significantly fewer FLOPs than full-transformer alternatives like TransUNet.

> **Latest stable run (2026-05-13):** Mean Dice **87.88%** on the Synapse validation set — trained for 219 epochs on a single NVIDIA Tesla T4 (~10.7 hours).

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
| 14×14 | Dual-Swin Block | Pure Transformer | Maximize global reasoning at bottleneck resolution |
| 14 → 224 | U-Net Decoder | Mixed | Multi-scale upsampling with skip connections |

### Key Components

- **EfficientNet-B3 Encoder** — pretrained CNN backbone for low-level feature extraction
- **Parallel Hybrid Block** — runs CNN and Transformer branches in parallel, fused via a **Gated Fusion** module using learnable channel-wise attention
- **Dual-Swin Block** — two stacked Swin Transformer blocks at the bottleneck for global context modelling
- **U-Net Decoder** — multi-scale upsampling with skip connections from all encoder stages
- **Deep Supervision** — auxiliary outputs at intermediate decoder levels (weights: 1.0 / 0.4 / 0.2)

---

## Performance

### Comparison with SOTA

| Model | Mean Dice | HD95 (mm) | Parameters | FLOPs | Memory |
|---|---|---|---|---|---|
| U-Net | 76.85% | 39.70 | 31M | 58B | 6 GB |
| TransUNet | 77.48% | 31.69 | 105M | 106B | 12 GB |
| Swin-UNet | 79.13% | 21.55 | 27M | 5.9B | 4 GB |
| **AsymPT** | **87.88%** | — | **~35–40M** | **28B** | **~8 GB** |

AsymPT targets the best efficiency-performance tradeoff: comparable or better Dice than Swin-UNet, at far lower FLOPs than TransUNet.

### Latest Stable Run — Synapse Validation (2026-05-13)

**Hardware:** NVIDIA Tesla T4 (single GPU, Kaggle)  
**Training:** 219 epochs (early stopped, patience=50) · batch size 12 · ~10.7 hours  
**Config:** lr=3e-4, warmup=10 epochs, cosine annealing, AMP, deep supervision, Focal-Dice loss

| Organ | Dice Score |
|---|---|
| Background | 99.45% |
| Spleen | 87.59% |
| Right Kidney | 92.02% |
| Left Kidney | 89.63% |
| Gallbladder | 88.90% |
| Esophagus | 88.07% |
| Liver | 83.93% |
| Stomach | 88.04% |
| Aorta | 84.87% |
| **Mean (excl. bg)** | **87.88%** |

> Best checkpoint from epoch 169 — Val Dice: **0.8788**

---

## Project Structure

```
AsymPT/
├── configs/
│   └── config.yaml               # Training hyperparameters
├── models/
│   ├── __init__.py
│   ├── asympt.py                 # Full model definition + get_parameter_groups()
│   ├── parallel_hybrid_block.py  # Core CNN-Transformer parallel block + Gated Fusion
│   ├── dual_swin_block.py        # Swin Transformer bottleneck (2 blocks)
│   ├── decoder.py                # U-Net style multi-scale decoder
│   └── encoder.py                # EfficientNet-B3 encoder wrapper
├── datasets/
│   ├── __init__.py
│   └── synapse.py                # Synapse Multi-Organ dataset + SynapseDataModule
├── utils/
│   ├── __init__.py
│   ├── augmentation.py           # Advanced augmentations (elastic, scale/crop, cutout)
│   ├── ema.py                    # Exponential Moving Average model wrapper
│   ├── losses.py                 # CombinedLoss (Dice + CE with label smoothing) + DeepSupervision
│   ├── metrics.py                # Dice, HD95 (per-class + mean)
│   └── visualization.py          # Organ-colored overlays, error maps, per-slice metrics
├── train.py                      # Full training pipeline with AMP, EMA, early stopping, TensorBoard
├── evaluate.py                   # Evaluation with per-class and per-sample metrics
├── inference.py                  # Inference on NIfTI, PNG, NPY, NPZ images
├── test_model.py                 # Model unit tests
├── Asympt_Workflow.ipynb         # End-to-end walkthrough notebook
├── Demo_Segmentation.ipynb       # Interactive demonstration notebook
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

# With CLI overrides (CLI takes precedence over config)
python train.py \
  --data_dir /path/to/synapse \
  --epochs 100 \
  --batch_size 8 \
  --lr 1e-4 \
  --deep_supervision \
  --amp
```

**Key training features:**
- Mixed precision training (`--amp`) via `torch.cuda.amp`
- Exponential Moving Average (EMA) for improved model generalization
- Advanced data augmentations (Elastic deformation, Cutout, Random scale/crop)
- Cosine annealing LR scheduler (η_min = 1e-6)
- Differential learning rates: encoder LR scaled by `--encoder_lr_scale` (default 0.1)
- Gradient clipping (`--grad_clip 1.0`)
- Early stopping with configurable patience (`--patience 15`)
- TensorBoard logging + training curve plots
- Checkpoint saving: `best_model.pth`, `latest.pth`, periodic `checkpoint_epochN.pth`
- Resume training from any checkpoint via `--resume`

### Evaluation

```bash
python evaluate.py \
  --checkpoint outputs/run_YYYYMMDD_HHMMSS/best_model.pth \
  --data_dir /path/to/synapse \
  --split test \
  --save_predictions
```

Outputs:
- `per_sample_results.csv` — per-image Dice and HD95 for every class
- `overall_metrics.txt` — mean Dice, mean HD95, per-class breakdown
- `predictions/` — visualizations (if `--save_predictions`)

### Demonstration

An interactive demonstration of the model's capabilities is available in `Demo_Segmentation.ipynb`. This notebook provides a straightforward way to load a pre-trained model, run inference on sample data, and comprehensively visualize the multi-organ segmentation results along with overlay generation and per-slice metrics.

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

AsymPT uses a **Combined Loss** of Dice + Cross-Entropy, newly enhanced with **Label Smoothing** to prevent overconfidence:

```
L_total = w_dice * L_dice + w_ce * L_ce(smoothed_labels)
```

With deep supervision enabled (default), the final loss is a weighted sum over 3 decoder outputs:

```
L_ds = 1.0 * L_main + 0.4 * L_aux1 + 0.2 * L_aux2
```

---

## Synapse Dataset

The model is evaluated on the **Synapse Multi-Organ CT Segmentation** dataset with 9 classes:

| Index | Organ |
|---|---|
| 0 | Background |
| 1 | Spleen |
| 2 | Right Kidney |
| 3 | Left Kidney |
| 4 | Gallbladder |
| 5 | Esophagus |
| 6 | Liver |
| 7 | Stomach |
| 8 | Aorta |

Request access at: [Synapse Multi-Atlas Segmentation Challenge](https://www.synapse.org/#!Synapse:syn3193805/wiki/89480)

---

## References

1. Chen, J., et al. (2021). *TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation*. [arXiv:2102.04306](https://arxiv.org/abs/2102.04306)
2. Liu, Z., et al. (2021). *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*. ICCV 2021. [arXiv:2103.14030](https://arxiv.org/abs/2103.14030)
3. Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML 2019. [arXiv:1905.11946](https://arxiv.org/abs/1905.11946)
4. Zhou, Z., et al. (2019). *UNet++: Redesigning Skip Connections to Exploit Multiscale Features*. IEEE TMI. [arXiv:1912.05074](https://arxiv.org/abs/1912.05074)
5. Cao, H., et al. (2021). *Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation*. [arXiv:2105.05537](https://arxiv.org/abs/2105.05537)

---

## License

MIT License © 2026 Satgun Singh Sodhi
