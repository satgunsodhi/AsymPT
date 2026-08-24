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
| **AsymPT** | **87.88%** | — | **~20M** | **28B** | **~8 GB** |

AsymPT targets the best efficiency-performance tradeoff: comparable or better Dice than Swin-UNet, at far lower FLOPs than TransUNet.

### Latest Stable Run — Synapse Validation (2026-05-13)

**Hardware:** NVIDIA Tesla T4 (single GPU, Kaggle)  
**Training:** 219 epochs (early stopped, patience=50) · batch size 12 · ~10.7 hours  
**Config:** lr=3e-4, warmup=10 epochs, cosine annealing, AMP, deep supervision, Dice-CE loss (dice_weight=1.5, ce_weight=1.0)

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

> Best checkpoint from epoch 169 — Val Dice: **0.8788** · Final train Dice: **~96.45%** (train–val gap ~8.5%)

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
│   └── visualization.py          # Organ-colored overlays, error maps, per-slice metrics, predictions grid
├── train.py                      # Full training pipeline with AMP, EMA, early stopping, TensorBoard
├── evaluate.py                   # Evaluation with per-class and per-sample metrics
├── inference.py                  # Inference on NIfTI, PNG, NPY, NPZ images
├── test_model.py                 # Model unit tests
├── Asympt_Workflow.ipynb         # End-to-end training & evaluation notebook (latest stable run)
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
  --epochs 400 \
  --batch_size 12 \
  --lr 3e-4 \
  --weight_decay 1e-4 \
  --patience 50 \
  --deep_supervision \
  --amp
```

**Key training features:**
- Mixed precision training (`--amp`) via `torch.cuda.amp`
- Exponential Moving Average (EMA) for improved model generalization
- Advanced data augmentations: **Elastic deformation**, **Cutout/random erasing**, **Random scale + crop** (see `utils/augmentation.py`)
- LR warmup (10 epochs, linear ramp from 1%) + Cosine annealing (η_min = 1e-6)
- Differential learning rates: encoder LR scaled by `--encoder_lr_scale` (default 0.1×)
- Gradient clipping (`--grad_clip 1.0`)
- Early stopping with configurable patience (`--patience 50` recommended)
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

The full end-to-end training workflow, including the latest stable run configuration and all bugfixes, is documented in `Asympt_Workflow.ipynb`.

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

AsymPT uses a **Combined Loss** of Dice + Cross-Entropy, enhanced with **Label Smoothing** to prevent overconfidence:

```
L_total = w_dice * L_dice + w_ce * L_ce(label_smoothing)
```

With deep supervision enabled (default), the final loss is a weighted sum over 3 decoder outputs:

```
L_ds = 1.0 * L_main + 0.4 * L_aux1 + 0.2 * L_aux2
```

**Recommended weights (from stable run):**
- `dice_weight = 1.5` — higher Dice weight improves per-class Dice directly
- `ce_weight = 1.0`
- `label_smoothing = 0.0` (default, can be tuned to reduce train–val gap)

An optional `focal_weight` parameter activates Focal Loss for handling hard negatives and very small organs (e.g. Esophagus, Aorta).

An optional `boundary_weight` parameter activates **Boundary Loss** (Kervadec et al., MIDL 2019) — a distance-transform-based loss that penalizes predictions far from true organ boundaries. Use with `boundary_warmup_start`/`boundary_warmup_end` to linearly ramp it in after initial training stabilises.

---

## Data Augmentation

`utils/augmentation.py` provides three augmentation strategies designed for abdominal CT:

| Function | Description | Probability |
|---|---|---|
| `elastic_deformation` | Smooth random displacement field (simulates soft-tissue motion) | 0.3 |
| `random_scale_crop` | Scale by 0.8–1.2×, then crop/pad back to 224×224 | 0.5 |
| `cutout` | Random rectangular holes erased from image (label unchanged) | 0.3 |

Call `apply_augmentation_pipeline(image, label)` to apply all three in sequence during training.

---

## Visualization

`utils/visualization.py` provides:

- `visualize_predictions_grid` — curated grid display (selects slices with most organs), showing input / GT / prediction / error map per row, with per-slice Dice score
- `compute_sample_dice` — per-class and mean Dice for a single 2-D slice
- `save_predictions_batch` — saves visualizations for a batch to disk
- `plot_training_curves` — training/validation loss and Dice curves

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

## Recommended Hyperparameters

Based on the latest stable run (best Val Dice 87.88%) and v5 improvements:

| Hyperparameter | Value | Notes |
|---|---|---|
| `lr` | `3e-4` | AdamW base LR for non-encoder params |
| `encoder_lr_scale` | `0.05` | Encoder gets 1.5e-5 (was 0.1×) |
| `weight_decay` | `1e-4` | |
| `batch_size` | `12` | Single T4 GPU; reduce to 8 for <16 GB |
| `epochs` | `500` | Allows warm-restarts to fully work |
| `patience` | `60` | Critical — v4 used 20 and regressed |
| `warmup_epochs` | `15` | Linear ramp 1% → 100% of LR |
| `lr_T0` | `30` | Warm-restart period (restarts at 30, 90, 210) |
| `lr_Tmult` | `2` | |
| `lr_eta_min` | `1e-6` | Lower floor for finer convergence |
| `swin_num_blocks` | `6` | Deeper Swin bottleneck (was 4) |
| `dice_weight` | `1.5` | |
| `ce_weight` | `1.0` | |
| `focal_weight` | `0.3` | Reduced from 0.5 (stacked reg. was too heavy) |
| `boundary_weight` | `0.5` | Boundary loss; ramp in from epoch 10–60 |
| `label_smoothing` | `0.05` | |
| `amp` | `True` | ~2× speedup |
| `grad_clip` | `1.0` | |

---

## Known Issues & Bug Fixes

The following issues were identified and fixed in the stable run (see commit `5a29a16`):

- **Loss key lookup**: `train_epoch` / `validate_epoch` must use `'total'` (not `'total_loss'`) when accessing the loss dict returned by `CombinedLoss`.
- **Metric access**: Use `.get('mean_dice', 0.0)` and `.get(class_idx, 0.0)` for safe access when a validation epoch returns no foreground samples.
- **Axes indexing**: When `num_show == 1`, `plt.subplots(1, 4)` returns a 1-D axes array; index as `axes[np.newaxis, :]` before 2-D row/col access.
- **Slice selection**: Replace `sum > 0` foreground filter with organ-class-ranked selection (score = `num_unique_organs × 1000 + fg_pixels`) for both visualisation and inference cells.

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
