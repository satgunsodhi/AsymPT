# AsymPT — Asymmetric Parallel Transformer

**AsymPT** is a hybrid CNN-Transformer architecture for **medical image segmentation**, designed around the principle of *Asymmetric Parallelism* — strategically placing transformer components only where they provide the most benefit, and CNN components where efficiency matters most.

Benchmarked on the **Synapse Multi-Organ Segmentation** dataset (8 organs + background), with far fewer parameters and FLOPs than full-transformer alternatives like TransUNet.

> **Results status (2026-11-03):** the first clean retrain (v2; `AsymPT_Workflow.ipynb`: model selection on held-out training volumes, test set scored once, per-case 3D Dice) gives **78.28 ± 7.90 Dice** at the native 512² grid (HD95 30.95 vox). A v3 rerun that only removes the mirror-flip augmentation (it caused left/right kidney swaps) is in progress; see [Clean retrain results](#clean-retrain-results-v2). The 87.88% / 88.44% figures from earlier runs were inflated — see [Performance](#performance).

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

### Evaluation protocol

All reported numbers come from `asympt/utils/eval3d.py`: single-pass `model(x)` (no test-time augmentation), slices stacked per case, **per-case 3D Dice** and **HD95 in voxels**, organs 1–8, on the 12 standard test volumes. Scores are given at the 224² model grid and at the native 512² label grid (predictions upsampled with nearest neighbour, as in TransUNet, on the exact inverse of the dataset's 224² downsampling: `eval3d.native_index`); the native-resolution Dice is the one comparable with published numbers, and the 224² Dice is reported alongside it.

### Published baselines (TransUNet protocol)

| Model | Mean Dice | Parameters | FLOPs |
|---|---|---|---|
| U-Net | 76.85% | 31M | 58B |
| TransUNet | 77.48% | 105M | 106B |
| Swin-UNet | 79.13% | 27M | 5.9B |
| **AsymPT** (v2 clean retrain, native 512²) | 78.28% | 20.1M | 30.0B |

### Clean retrain results (v2)

Kaggle T4, `AsymPT_Workflow.ipynb` at commit `1b051dc`, Drive folder `Retrain_v2_150ep`, finished 2026-11-03. Frozen
choice (held-out volumes case0033 / case0031 / case0010 only): 3 adjacent slices (dev3s held-out Dice 82.12 vs dev2d
80.03), no post-processing. 12 test volumes, scored once.

| Row | Model | Train vols | Input | Selection | Native Dice | Native HD95 (vox) | 224² Dice | 224² HD95 (vox) |
|---|---|---|---|---|---|---|---|---|
| 1 / **2** | **final18** (headline) | 18 | 3 adjacent slices | last epoch (150) | **78.28 ± 7.90** | 30.95 ± 31.65 | 79.96 ± 8.12 | 15.19 ± 15.36 |
| 3 | dev2d | 15 | replicated | last epoch | 76.85 ± 9.55 | 33.28 | 78.42 | 16.62 |
| 4 | dev2d | 15 | replicated | best held-out (ep 60) | 76.81 ± 9.61 | 35.09 | 78.12 | 17.86 |
| 5 | dev3s | 15 | 3 adjacent slices | last epoch | 77.15 ± 8.49 | 25.92 | 78.80 | 12.86 |
| 6 | dev3s | 15 | 3 adjacent slices | best held-out (ep 55) | 77.08 ± 8.59 | 26.85 | 78.40 | 13.00 |
| 7 | old epoch 214 (reference, test-selected) | 18 | replicated | best test Dice | 71.89 ± 10.74 | 42.13 | 73.38 | 19.97 |
| 8 | old epoch 302 (reference, test-selected) | 18 | replicated | best test Dice | 72.25 ± 11.63 | 37.77 | 73.63 | 18.71 |

**v2's native numbers use the old upsampling** (`scipy.ndimage.zoom(order=0)`), which lands predictions about one native pixel off the dataset's 224² grid and caps a perfect prediction at 94.72 mean Dice (97.09 with the fix, measured on the training labels). They are therefore underestimated; v3 and later use `eval3d.native_index`.

Rows 1 and 2 are identical: the held-out post-processing choice was `base` (none). ± = std of per-case means over the
12 test volumes (ddof=1).

Headline per-organ Dice (native): Aorta 85.78 · Gallbladder 59.22 · Left Kidney 81.95 · Right Kidney 74.31 ·
Liver 94.57 · Pancreas 64.99 · Spleen 84.77 · Stomach 80.65.

Native-Dice margins of the headline: +1.43 vs U-Net (76.85), +0.80 vs TransUNet (77.48), −0.85 vs Swin-Unet (79.13),
−1.92 vs Swin UNETR (80.20). Table IV: 20.13M parameters, 30.01 GFLOPs.

**Known failure: left/right kidney swaps.** In 6 of the 12 test cases at least one kidney has HD95 of 117–191 vox
(roughly the distance between the two kidneys), and case0003, case0008 and case0029 lose most of their kidney Dice
(e.g. case0008 right kidney 6.97). The cause is the training augmentation: random horizontal / vertical flips mirror
the anatomy while the left / right kidney labels stay put, so the model cannot use body side to tell the kidneys apart.

**v3 (in progress):** identical protocol with `MIRROR_FLIPS = False` (90° rotations kept), Drive folder
`Retrain_v3_noflip_150ep`, commit `e307062`. v2 stays as the documented earlier run; v3 must not be chosen over v2
by its test score.

### Earlier figures (superseded, not comparable)

The 87.88% (v3) and 88.44% (v6) "Mean Dice" figures below were **slice-pooled** 2D Dice that counted slices where an organ is absent from both prediction and label as Dice = 1, and the checkpoints were **selected on the test set**. Those runs also trained with the ImageNet encoder weights accidentally re-initialised. Under the 3D per-case protocol the old epoch-214 checkpoint scores 73.38 ± 11.01 Dice (still test-selected, reference only). They are kept here only as a record of the development history.

**v6 run (historical):** Tesla T4 · 178 epochs (best checkpoint epoch 128) · batch size 12 · `lr=3e-4`, `encoder_lr_scale=0.1`, `warmup_epochs=15`, cosine to `eta_min=1e-5`, AMP, EMA ($\beta=0.999$), soft sqrt class weights (`[0.7, 2.0]`), Boundary Loss ($w=0.5$).

| Organ | Slice-pooled Dice (v6, inflated) | Previous v3 (inflated) | Delta |
|---|---|---|---|
| Background | 99.51% | 99.45% | +0.06 pp |
| Aorta | 87.18% | 87.59% | -0.41 pp |
| Gallbladder | 92.06% | 92.02% | +0.04 pp |
| Left Kidney | 89.95% | 89.63% | +0.32 pp |
| Right Kidney | 90.35% | 88.90% | **+1.45 pp** |
| Liver | 88.11% | 88.07% | +0.04 pp |
| Pancreas | 85.32% | 83.93% | **+1.39 pp** |
| Spleen | 88.91% | 88.04% | **+0.87 pp** |
| Stomach | 85.61% | 84.87% | **+0.74 pp** |
| **Mean (excl. bg)** | **88.44%** | **87.88%** | **+0.56 pp** |

> Historical checkpoint `best_model_epoch_128.pth`: slice-pooled 0.8844 (not a per-case 3D score).

---

## Project Structure

```
AsymPT/
├── AGENTS.md                   # Strict academic research evaluation constraints (No TTA rule)
├── AsymPT_Workflow.ipynb       # The paper notebook: clean retrain, test scoring, Table IV, Figure 2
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
├── asympt/                       # The installable package (pip install git+...)
│   ├── models/
│   │   ├── asympt.py             # Full model definition + get_parameter_groups()
│   │   ├── parallel_hybrid_block.py  # Core CNN-Transformer parallel block + Gated Fusion
│   │   ├── dual_swin_block.py    # Swin Transformer bottleneck (6 blocks) + GCV
│   │   ├── decoder.py            # AFNetDecoder with attention gates & multi-skips
│   │   └── encoder.py            # EfficientNet-B3 encoder wrapper
│   ├── datasets/
│   │   ├── synapse.py            # CachedSynapseDataset (train.py) + class names
│   │   └── slice_dataset.py      # SynapseSliceDataset, Adj3, held-out split helpers
│   └── utils/
│       ├── augmentation.py       # Elastic deformation, scale-crop, cutout
│       ├── ema.py                # EMA of parameters and BatchNorm buffers
│       ├── eval3d.py             # Shared per-case 3D scorer (224² and native 512²)
│       ├── finetune.py           # Fine-tuning loop with held-out selection
│       ├── train_scratch.py      # Resumable, time-budgeted from-scratch training
│       ├── losses.py             # CombinedLoss (Dice + CE + Focal + Boundary) + DeepSupervision
│       ├── metrics.py            # Slice-level Dice / HD95 (training monitor)
│       ├── profiling.py          # Stage-wise parameter / FLOP table
│       └── visualization.py      # Organ-colored overlays, error maps, per-slice metrics
├── tests/                        # pytest suite
├── train.py                      # Training script (AMP, EMA, held-out 3D validation)
├── evaluate.py                   # Per-case 3D evaluation of a checkpoint (no TTA)
├── inference.py                  # Inference on NIfTI volumes and PNG / NPY / NPZ images
├── test_model.py                 # Model smoke tests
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

Scoring is the shared protocol in `asympt/utils/eval3d.py`: single-pass `model(x)` (no TTA), per-case 3D Dice (%) and HD95 in voxels ("vox"), at 224² and at the native 512² label grid. `--input rep|adj3` and `--post base|lcc|cc_frac_0.2|cc_frac_0.1|selective_lcc` select the input mode and post-processing.

Outputs:
- `summary.csv` — one row per resolution (`224`, `native`): headline Dice / HD95 (vox) with std over cases, plus per-organ means
- `per_case_224.csv`, `per_case_native.csv` — per-case, per-organ Dice and HD95 (vox)
- `predictions/` — predicted label volumes `<case>.npy` (if `--save_predictions`)

### Paper notebook

`AsymPT_Workflow.ipynb` is the single end-to-end notebook behind the paper (run on Kaggle, T4). It installs this package from GitHub, trains the two development models and the final 18-volume model with held-out selection (resumable across 12 h sessions via Google Drive), scores the 12 test volumes once, and writes the results tables (224² and native 512²), per-organ / per-case CSVs, Table IV, baseline margins, the LaTeX row and the Figure 2 panels to `outputs/retrain/`.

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

The v6 recipe (used by `train.py` defaults and the clean retrain, which trains 150 epochs without early stopping):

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
