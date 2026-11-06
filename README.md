# AsymPT — Asymmetric Parallel Transformer

**AsymPT** is a hybrid CNN-Transformer architecture for **medical image segmentation**, designed around the principle of *Asymmetric Parallelism* — strategically placing transformer components only where they provide the most benefit, and CNN components where efficiency matters most.

Benchmarked on the **Synapse Multi-Organ Segmentation** dataset (8 organs + background) with 20.1M parameters, about a fifth of TransUNet's 105.3M.

> **Results (2026-11-06):** the headline model **v4** (224² input, upright training) scores **82.31 ± 5.64 Dice** at the native 512² grid (HD95 7.97 vox) and 83.06 ± 5.70 at 224². The same network at **336²** input, reported as a separate row, scores **83.62 ± 6.04**. Protocol: every model choice made on held-out training volumes, last epoch, test set scored once, per-case 3D Dice, no TTA; see [Final results](#final-results-reported). Weights are in the [latest release](https://github.com/satgunsodhi/AsymPT/releases/latest). The 87.88% / 88.44% figures from earlier development runs were inflated; see [Earlier figures](#earlier-figures-superseded-not-comparable).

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
| U-Net | 76.85% | 34.5M | 65.5G |
| TransUNet | 77.48% | 105.3M | 38.5G |
| UNETR (3D) | 78.35%‡ | 92.5M | 75.8G |
| Swin-UNet | 79.13% | 27.1M | 5.9G |
| MISSFormer | 81.96% | 35.5M | 7.3G |
| Swin UNETR (3D) | 83.48%‡ | 62.8M | 384.2G |
| EMCAD (PVT-EMCAD-B2) | 83.63%† | 26.8M | 5.6G |
| LUCF-Net | 84.14% | 6.9M | 6.6G |
| MERIT (Cascaded) | 84.90%† | 147.9M | 33.3G |
| AsymPT v3 (earlier run, disclosed) | 81.41% | 20.1M | 30.0G |
| **AsymPT v4** (headline, 224²) | **82.31%** | 20.1M | 30.0G |
| AsymPT, 336² input (separate row) | 83.62% | 20.1M | 67.7G |

AsymPT rows: native 512² Dice. Sources: Dice from each model's paper (U-Net as reported by Swin-Unet; UNETR and Swin
UNETR as retrained in 3D by UNETR++). Parameters / FLOPs: U-Net to MISSFormer from M3-TransUNet (224² input), 3D
models from UNETR++, EMCAD, LUCF-Net and MERIT from their own papers. Published counts come from different profilers
and often count one multiply-add as one FLOP; AsymPT's counts use two (PyTorch FLOP counter), so FLOPs are indicative
only.

† The released training code scores the test set during training and keeps the checkpoint with the best test Dice.

‡ Retrained by UNETR++, whose released inference averages mirrored predictions by default (flip TTA); these rows
probably include it. AsymPT uses the last epoch, a single forward pass and no TTA.

### Final results (reported)

`AsymPT_Orientation_Resolution.ipynb` with `asympt` at commit `b0509a4`, same protocol and recipe as v3 (below), two
changes each tested against v3:

1. **Upright training (v4).** No random 90° rotations; small rotations of up to ±20° instead
   (`SynapseSliceDataset(rot90=False, small_rotation_deg=20)`). The rule was fixed before training: adopt it only if a
   15-volume model trained this way beats v3's on the held-out volumes (case0033 / case0031 / case0010, mean Dice over
   epochs 135–150) by at least 0.5. Result: 85.26 vs 83.76 (+1.50), so the final 18-volume model trained upright (v4)
   became the headline (`orientation_choice.json`).
2. **336² input.** The same network (20,129,745 parameters, 67.70 GFLOPs instead of 30.01) trained at 336² with the
   upright augmentation, batch 12. Reported as a separate row whatever its score, never as the headline.

Training ran on Colab T4 sessions resumed through Google Drive; test scoring ran once on Kaggle (CPU), where v3 was
re-scored as a check (81.41 / 82.04, as reported). All models: last epoch (150), EMA weights, no TTA. CSVs and logs:
`outputs/orientation_resolution/`; executed notebooks of every session: [`runs/`](runs/MANIFEST.md).

| Model | Input | Augmentation | Native Dice | Native HD95 (vox) | Model-grid Dice | Model-grid HD95 (vox) |
|---|---|---|---|---|---|---|
| v3 (earlier run, re-scored) | 224² | 90° rotations | 81.41 ± 4.94 | 15.52 ± 21.82 | 82.04 ± 5.01 | 8.46 ± 11.34 |
| **v4 (headline)** | 224² | upright | **82.31 ± 5.64** | 7.97 ± 6.65 | 83.06 ± 5.70 | 4.58 ± 4.11 |
| 336² (separate row) | 336² | upright | 83.62 ± 6.04 | 9.35 ± 8.08 | 83.97 ± 6.04 | 7.14 ± 6.10 |

Model grid = 224² for v3 / v4 and 336² for the 336² model. ± = std of per-case means over the 12 test volumes.

Paired per-case differences (native Dice, 12 test volumes): upright vs v3 **+0.90** (SE 0.34; 10 of 12 cases
improved); 336² vs 224² with the same augmentation **+1.31** (SE 0.30; 11 of 12 improved).

| Native Dice | Aorta | Gallbladder | L. Kidney | R. Kidney | Liver | Pancreas | Spleen | Stomach |
|---|---|---|---|---|---|---|---|---|
| v3 | 88.95 | 56.49 | 89.73 | 86.08 | 95.05 | 67.15 | 87.60 | 80.21 |
| **v4** | 88.11 | 60.79 | 88.39 | 84.31 | 95.24 | 70.25 | 88.06 | 83.33 |
| 336² | 90.79 | 61.77 | 89.34 | 85.40 | 95.98 | 73.01 | 89.11 | 83.56 |

Native-Dice margins of v4: +5.46 vs U-Net, +4.83 vs TransUNet, +3.96 vs UNETR (3D), +3.18 vs Swin-Unet, +0.35 vs
MISSFormer, −1.17 vs Swin UNETR (3D); it stays below EMCAD, LUCF-Net and MERIT (table above).

**Remaining failures (all three models):** case0008 kidneys (v4: Dice 39.7 / 9.5), gallbladder missed in case0035
(Dice 0), spleen in case0003 and case0032 (v4: Dice 62.0 / 54.2, HD95 65 / 72 vox).

### Earlier run: v3 (no mirror flips; superseded by v4)

Kaggle T4, `AsymPT_Workflow.ipynb` with `asympt` at commit `38db91e`, Drive folder `Retrain_v3_noflip_150ep`,
finished 2026-11-04 in one 10.2 h session. Same protocol and recipe as v2 except `MIRROR_FLIPS = False` (90° rotations
kept). Frozen choice (held-out volumes case0033 / case0031 / case0010 only): 3 adjacent slices (dev3s held-out Dice
83.69 vs dev2d 82.96), no post-processing (held-out Dice: base 83.69 > cc_frac_0.2 83.31 > selective_lcc 82.68 >
lcc 82.39). 12 test volumes, scored once. CSVs and log: `outputs/retrain_run_v3/`; executed notebook:
`runs/AsymPT_Workflow_v3_executed.ipynb` (see [`runs/MANIFEST.md`](runs/MANIFEST.md) for the three edits made to the
repository copy afterwards).

| Row | Model | Train vols | Input | Selection | Native Dice | Native HD95 (vox) | 224² Dice | 224² HD95 (vox) |
|---|---|---|---|---|---|---|---|---|
| 1 / **2** | **final18** (v3 headline) | 18 | 3 adjacent slices | last epoch (150) | **81.41 ± 4.94** | 15.52 ± 21.82 | 82.04 ± 5.01 | 8.46 ± 11.34 |
| 3 | dev2d | 15 | replicated | last epoch | 80.12 ± 6.09 | 15.80 | 80.73 | 8.87 |
| 4 | dev2d | 15 | replicated | best held-out (ep 85) | 80.84 ± 6.22 | 16.14 | 81.40 | 9.04 |
| 5 | dev3s | 15 | 3 adjacent slices | last epoch | 81.00 ± 5.43 | 16.16 | 81.64 | 8.91 |
| 6 | dev3s | 15 | 3 adjacent slices | best held-out (ep 120) | 81.04 ± 5.33 | 14.97 | 81.65 | 8.40 |
| 7 | old epoch 214 (reference, test-selected) | 18 | replicated | best test Dice | 72.91 ± 10.94 | 42.04 | 73.38 | 19.97 |
| 8 | old epoch 302 (reference, test-selected) | 18 | replicated | best test Dice | 73.17 ± 11.84 | 37.74 | 73.63 | 18.71 |

Rows 1 and 2 are identical: the held-out post-processing choice was `base` (none). ± = std of per-case means over the
12 test volumes (ddof=1).

v3 per-organ Dice, native (224² in brackets): Aorta 88.95 (90.43) · Gallbladder 56.49 (57.07) ·
Left Kidney 89.73 (90.53) · Right Kidney 86.08 (86.83) · Liver 95.05 (95.29) · Pancreas 67.15 (67.56) ·
Spleen 87.60 (88.22) · Stomach 80.21 (80.35).

Native-Dice margins of v3 (baseline values and sources as in the paper's Table I): +4.56 vs U-Net (76.85),
+3.93 vs TransUNet (77.48), +3.06 vs UNETR (78.35, 3D), +2.28 vs Swin-Unet (79.13), −0.55 vs MISSFormer (81.96),
−2.07 vs Swin UNETR (83.48, 3D). Table IV: 20.13M parameters, 30.01 GFLOPs (PyTorch counter, 2 FLOPs per multiply-add).

**Earlier run (disclosed in the paper).** An earlier run with random horizontal / vertical flips and an otherwise
identical protocol (v2, below) showed left/right kidney swaps on the test set; flips mirror the anatomy while the kidney
labels keep their side, so they were removed. v2 scored 79.96 Dice at 224² vs 82.04 for this run (the like-for-like
comparison: v2's native numbers predate the native-scoring fix). Kidney or spleen HD95 above 50 vox: 13 cases in v2, 2 in v3.

**Remaining failures (v3):** case0008 kidneys (Dice 53.5 / 7.4 with small HD95: under-segmentation, not a swap), case0003
spleen (HD95 217 vox: a distant false-positive patch), gallbladder missed in case0035 (Dice 0).

**Native-scoring fix, measured:** rows 7 and 8 are the same checkpoints as in v2. Their 224² scores are identical
(73.38 / 73.63), while their native Dice rose from 71.89 / 72.25 to 72.91 / 73.17, so the fix adds about +1 native Dice
and changes nothing else.

### Earlier run: v2 (with mirror flips; superseded)

Kaggle T4, `AsymPT_Workflow.ipynb` at commit `1b051dc`, Drive folder `Retrain_v2_150ep`, finished 2026-11-03 (CSVs and
log: `outputs/retrain_run/`). Frozen
choice (held-out volumes case0033 / case0031 / case0010 only): 3 adjacent slices (dev3s held-out Dice 82.12 vs dev2d
80.03), no post-processing. 12 test volumes, scored once.

| Row | Model | Train vols | Input | Selection | Native Dice | Native HD95 (vox) | 224² Dice | 224² HD95 (vox) |
|---|---|---|---|---|---|---|---|---|
| 1 / **2** | **final18** (v2 headline) | 18 | 3 adjacent slices | last epoch (150) | **78.28 ± 7.90** | 30.95 ± 31.65 | 79.96 ± 8.12 | 15.19 ± 15.36 |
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

Native-Dice margins of the v2 headline (old scorer): +1.43 vs U-Net (76.85), +0.80 vs TransUNet (77.48), −0.85 vs
Swin-Unet (79.13), −5.20 vs Swin UNETR (83.48; an unsourced 80.20 was used at the time).

**Known failure: left/right kidney swaps.** In 6 of the 12 test cases at least one kidney has HD95 of 117–191 vox
(roughly the distance between the two kidneys), and case0003, case0008 and case0029 lose most of their kidney Dice
(e.g. case0008 right kidney 6.97). The cause is the training augmentation: random horizontal / vertical flips mirror
the anatomy while the left / right kidney labels stay put, so the model cannot use body side to tell the kidneys apart.

This finding led to the reported run above (`MIRROR_FLIPS = False`). Since it came from the test set, the change is
disclosed in the paper and v3 is reported regardless of its score.

### Earlier figures (superseded, not comparable)

The 87.88% and 88.44% "Mean Dice" figures below come from development runs (labelled v1–v6 at the time; unrelated to
the v2–v4 labels of the clean runs above). They were **slice-pooled** 2D Dice that counted slices where an organ is absent from both prediction and label as Dice = 1, and the checkpoints were **selected on the test set**. Those runs also trained with the ImageNet encoder weights accidentally re-initialised. Under the 3D per-case protocol the old epoch-214 checkpoint scores 73.38 ± 11.01 Dice (still test-selected, reference only). They are kept here only as a record of the development history.

**Dev run v6 (historical):** Tesla T4 · 178 epochs (best checkpoint epoch 128) · batch size 12 · `lr=3e-4`, `encoder_lr_scale=0.1`, `warmup_epochs=15`, cosine to `eta_min=1e-5`, AMP, EMA ($\beta=0.999$), soft sqrt class weights (`[0.7, 2.0]`), Boundary Loss ($w=0.5$).

| Organ | Slice-pooled Dice (dev run v6, inflated) | Dev run v3 (inflated) | Delta |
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
├── AsymPT_Workflow.ipynb       # Clean retrain (v2, v3): held-out choices, test scoring, Table IV, Figure 2
├── AsymPT_Orientation_Resolution.ipynb # Final experiments: upright training (v4 headline), 336² input
├── configs/
│   └── config.yaml             # Training hyperparameters
├── docs/                       # Comprehensive documentation suite
│   ├── README.md               # Documentation hub & table of contents
│   ├── ARCHITECTURE.md         # In-depth architectural specification
│   ├── DATASET_AND_AUGMENTATION.md # Synapse data, RAM caching, and augmentations
│   ├── LOSSES_AND_TRAINING.md  # Loss formulation, optimizer, and training loop
│   ├── EVALUATION_AND_BENCHMARKS.md # Evaluation protocols and benchmark results
│   ├── API_REFERENCE.md        # Complete symbol-by-symbol code reference
│   └── TECHNICAL_DIARY.md      # Chronological engineering diary (Phases 1–10)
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
├── outputs/                      # Results CSVs and logs: retrain_run (v2), retrain_run_v3, orientation_resolution
├── runs/                         # Executed notebooks: every session of the final experiments (+ stitched), the v3 run
├── tests/                        # pytest suite
├── train.py                      # Training script (AMP, EMA, held-out 3D validation)
├── evaluate.py                   # Per-case 3D evaluation of a checkpoint (no TTA)
├── inference.py                  # Inference on NIfTI volumes and PNG / NPY / NPZ images
├── test_model.py                 # Model smoke tests
├── LICENSE                       # MIT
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

### Pretrained weights

The three models of the [final results](#final-results-reported) are attached to the
[latest release](https://github.com/satgunsodhi/AsymPT/releases/latest): EMA weights of the last epoch (150), 81 MB
each, loadable with `torch.load(..., weights_only=True)`. Input: 3 adjacent CT slices, as in training.

| File | Model | Input size | Native Dice | SHA-256 |
|---|---|---|---|---|
| `asympt_v4_upright_224.pth` | v4 (headline) | 224² | 82.31 | `c8f44d5a5b50fbd1d2d3a712e0c05b784c84c8b6c9b92df4f6dd15da993bc919` |
| `asympt_upright_336.pth` | 336² row | 336² | 83.62 | `267298e2719582bd5f2b0928625969527378cc6ac81da3cd6642137b1e244133` |
| `asympt_v3_224.pth` | v3 (earlier run) | 224² | 81.41 | `994aefebc2c6bbe22cd31d81e57a640d81dcadf2e613eab8561bbc0ba593591f` |

The EMA weights are already applied, so pass `--no-use_ema` to `evaluate.py` and `inference.py`; both read the input
mode and size from the file. In Python:

```python
import torch
from asympt.models.asympt import AsymPT
from asympt.utils.eval3d import model_kwargs_from_checkpoint

ckpt = torch.load('asympt_v4_upright_224.pth', map_location='cpu', weights_only=True)
model = AsymPT(pretrained=False, use_deep_supervision=True, **model_kwargs_from_checkpoint(ckpt))
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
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
# A release file (EMA already applied)
python evaluate.py \
  --checkpoint asympt_v4_upright_224.pth \
  --data_dir /path/to/synapse \
  --split test \
  --no-use_ema \
  --save_predictions

# A checkpoint from train.py (EMA applied at load time, the default)
python evaluate.py --checkpoint outputs/run_YYYYMMDD_HHMMSS/best_model.pth --data_dir /path/to/synapse
```

Scoring is the shared protocol in `asympt/utils/eval3d.py`: single-pass `model(x)` (no TTA), per-case 3D Dice (%) and HD95 in voxels ("vox"), at 224² and at the native 512² label grid. `--input rep|adj3` and `--post base|lcc|cc_frac_0.2|cc_frac_0.1|selective_lcc` select the input mode and post-processing.

Outputs:
- `summary.csv` — one row per resolution (`224`, `native`): headline Dice / HD95 (vox) with std over cases, plus per-organ means
- `per_case_224.csv`, `per_case_native.csv` — per-case, per-organ Dice and HD95 (vox)
- `predictions/` — predicted label volumes `<case>.npy` (if `--save_predictions`)

### Paper notebook

`AsymPT_Workflow.ipynb` is the end-to-end notebook of the clean retrain (v2, v3; run on Kaggle, T4). It installs this package from GitHub, trains the two development models and the final 18-volume model with held-out selection (resumable across 12 h sessions via Google Drive), scores the 12 test volumes once, and writes the results tables (224² and native 512²), per-organ / per-case CSVs, Table IV, baseline margins, the LaTeX row and the Figure 2 panels to `outputs/retrain/`.

`AsymPT_Orientation_Resolution.ipynb` runs two follow-up experiments on the same protocol, each changing one thing from v3:
**upright training** (no random 90° rotations, small ±20° rotations instead; `SynapseSliceDataset(rot90=False, small_rotation_deg=20)`)
and **336² input** (same architecture, 67.70 GFLOPs instead of 30.01). Upright training is first compared with v3 on the
held-out volumes only and becomes the new headline (v4) only if it wins by a fixed margin (it did: +1.50); the 336²
model is reported as a separate row. Outputs go to `outputs/orientation_resolution/`; the run spanned several
sessions, whose executed notebooks are in `runs/` (see [`runs/MANIFEST.md`](runs/MANIFEST.md)).

Both notebooks are kept as they ran. The repository was private then, so on Kaggle they install the package with a
`GITHUB_TOKEN` secret and keep resume state in Google Drive (`GDRIVE_*` secrets); with the public repository the
token is no longer needed (`pip install git+https://github.com/satgunsodhi/AsymPT.git@<commit>`, the commit pinned
in the notebook). Run outside Kaggle, they skip Drive and work from `./data/synapse` and `./outputs`, with `asympt`
installed beforehand.

### Inference

```bash
# Single NIfTI image
python inference.py \
  --checkpoint asympt_v4_upright_224.pth --no-use_ema \
  --image /path/to/scan.nii.gz \
  --save_overlay

# Batch directory
python inference.py \
  --checkpoint asympt_v4_upright_224.pth --no-use_ema \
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

**Loss weights (the dev-run v6 recipe, used by every run above):**
- `dice_weight = 1.5`
- `ce_weight = 1.0`
- `label_smoothing = 0.05`
- `focal_weight = 0.3`
- `boundary_weight = 0.5` (linearly ramped from epoch 10 to 60)

---

## Recommended Hyperparameters

The dev-run v6 recipe (used by `train.py` defaults and by the clean runs v2–v4, which train 150 epochs without early stopping):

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
| `swin_num_blocks` | `6` | Deeper Swin bottleneck (20.13M parameters in total) |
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
