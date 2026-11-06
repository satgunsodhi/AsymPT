# AsymPT: Evaluation Protocols & Benchmark Results

This document defines the evaluation standards, mathematical formulation of metrics, baseline comparative performance, ablation history across training iterations, error analysis methods, and academic research constraints for **AsymPT**.

---

## 1. 🚫 Strict Academic Research Rule: Zero Test-Time Augmentation (TTA)

> [!IMPORTANT]
> **Academic Benchmark Standard Compliance**  
> AsymPT is an academic research project evaluating architectural and loss contributions against standard medical segmentation baselines (TransUNet, SwinUNETR, nnU-Net, MISSFormer).
> 
> 1. **Zero TTA Policy:**
>    - **NEVER** enable or report metrics using Test-Time Augmentation (`--tta`, `predict_with_tta`, horizontal/vertical flip averaging, or multi-scale TTA).
>    - All validation metrics, test scores, and reported benchmark results must reflect **single-pass, unaugmented inference** (`model(x)`).
> 2. **Scientific Rationale:**
>    - TTA averages several augmented predictions and usually raises Dice, so TTA scores are not comparable with single-forward-pass results.

---

## 2. Evaluation Metrics Formulation: [`asympt/utils/metrics.py`](../asympt/utils/metrics.py)

### 2.1 Dice Similarity Coefficient (DSC)
Measures the volumetric spatial overlap between the binary prediction mask $\mathbf{P}_c$ and ground truth mask $\mathbf{G}_c$ for each class $c \in \{1, \dots, K-1\}$ (excluding background):

$$\text{DSC}(\mathbf{P}_c, \mathbf{G}_c) = \frac{2 |\mathbf{P}_c \cap \mathbf{G}_c|}{|\mathbf{P}_c| + |\mathbf{G}_c| + \epsilon}$$

- **Implementation:** [`compute_dice_coefficient`](../asympt/utils/metrics.py#L17-L44).
- **Mean Dice:** $\text{mDice} = \frac{1}{K-1} \sum_{c=1}^{K-1} \text{DSC}(\mathbf{P}_c, \mathbf{G}_c)$.

### 2.2 95th-Percentile Hausdorff Distance (HD95)
Measures the 95th percentile distance between the predicted boundary surface $\partial \mathbf{P}_c$ and true boundary surface $\partial \mathbf{G}_c$:

$$\text{HD95}(\mathbf{P}_c, \mathbf{G}_c) = \max\left( \mathcal{P}_{95}\left( \min_{y \in \partial \mathbf{G}_c} \|x - y\| \right), \; \mathcal{P}_{95}\left( \min_{x \in \partial \mathbf{P}_c} \|y - x\| \right) \right)$$

- **Implementation:** [`compute_hausdorff_95`](../asympt/utils/metrics.py#L47-L90) computes exact Euclidean distance transforms on surface boundary difference masks using `scipy.ndimage.distance_transform_edt`.

### 2.3 Non-Empty Foreground Filtering
During 3D CT volume evaluation, non-organ slices (pure background) are handled appropriately to prevent $0/0$ anomalies distorting anatomical averages ([`asympt/utils/visualization.py`](../asympt/utils/visualization.py), [`docs/TECHNICAL_DIARY.md`](../docs/TECHNICAL_DIARY.md)).

---

## 3. Synapse Multi-Organ Benchmark Results

### 3.1 Comparison with Published State-of-the-Art
Evaluated on the Synapse Multi-Organ Abdominal CT dataset (8 foreground organ classes, standard benchmark protocol, single-pass inference) ([`README.md`](../README.md#performance), [`AsymPT_Orientation_Resolution.ipynb`](../AsymPT_Orientation_Resolution.ipynb)):

| Architecture | Mean Dice (mDSC) | HD95 (published, mm) | Parameters | FLOPs |
| :--- | :--- | :--- | :--- | :--- |
| **U-Net** (Ronneberger et al., 2015) | 76.85% | 39.70 | 34.5M | 65.5G |
| **TransUNet** (Chen et al., 2021) | 77.48% | 31.69 | 105.3M | 38.5G |
| **UNETR** (Hatamizadeh et al., 2022; 3D) | 78.35%‡ | 18.59 | 92.5M | 75.8G |
| **Swin-UNet** (Cao et al., 2022) | 79.13% | 21.55 | 27.1M | 5.9G |
| **MISSFormer** (Huang et al., 2023) | 81.96% | 18.20 | 35.5M | 7.3G |
| **Swin UNETR** (Hatamizadeh et al., 2022; 3D) | 83.48%‡ | 10.55 | 62.8M | 384.2G |
| **EMCAD** (Rahman et al., 2024; PVT-EMCAD-B2) | 83.63%† | 15.68 | 26.8M | 5.6G |
| **LUCF-Net** (She et al., 2025) | 84.14% | 14.36 | 6.9M | 6.6G |
| **MERIT** (Rahman & Marculescu, 2024; Cascaded) | 84.90%† | 13.22 | 147.9M | 33.3G |
| AsymPT v3 (§3.1.2, earlier run, native 512²) | 81.41% | 15.52 **vox** (not mm) | 20.1M | 30.0G |
| **AsymPT v4** (§3.1.3, headline, native 512²) | **82.31%** | 7.97 **vox** (not mm) | 20.1M | 30.0G |
| AsymPT, 336² input (§3.1.3, separate row, native 512²) | 83.62% | 9.35 **vox** (not mm) | 20.1M | 67.7G |

Sources (paper Table I): Dice / HD95 from each model's paper; U-Net as reported by Swin-Unet; UNETR and Swin UNETR are
3D models as retrained by UNETR++. Parameters / FLOPs: U-Net to MISSFormer from M3-TransUNet (224² input), 3D models
from UNETR++, EMCAD, LUCF-Net and MERIT from their own papers. Published counts often count one multiply-add as one FLOP; AsymPT's count (PyTorch FLOP counter) uses two, so
FLOPs are indicative only. Published HD95 is in mm, ours in voxels: not compared.

† The released training code scores the test set during training and keeps the checkpoint with the best test Dice.

‡ Retrained by UNETR++, whose released inference averages mirrored predictions by default (flip TTA); these rows
probably include it. AsymPT uses the last epoch, a single forward pass and no TTA.

> ⚠️ **The 87.88% and 88.44% figures in §3.2–3.3 (development runs, labelled v1–v6 at the time and unrelated to the
> clean runs v2–v4 of §3.1.1–3.1.3) are superseded and must not be compared with the rows above.**
> They are slice-pooled 2D Dice in which a slice with an organ absent from both prediction and label counts as Dice = 1,
> the checkpoints were selected on the test volumes, and those runs trained with the ImageNet encoder weights
> accidentally re-initialised. Under the per-case 3D protocol (`asympt/utils/eval3d.py`) the old epoch-214 checkpoint
> scores 73.38 ± 11.01 Dice (still test-selected, reference only). Clean numbers come from `AsymPT_Workflow.ipynb`
> (v2, v3) and `AsymPT_Orientation_Resolution.ipynb` (v4, 336²): held-out selection, test set scored once, Dice at
> the native 512² grid for the published comparison.

### 3.1.1 Earlier run v2, with mirror flips (2026-11-03; superseded by §3.1.2)

`AsymPT_Workflow.ipynb` at commit `1b051dc`, Kaggle T4, Drive folder `Retrain_v2_150ep`. Held-out volumes
case0033 / case0031 / case0010. Frozen choice: 3 adjacent slices (dev3s held-out Dice 82.12 vs dev2d 80.03), no
post-processing (held-out Dice: base 82.12 > cc_frac_0.2 81.82 > selective_lcc 81.27 > lcc 81.17). The results
tables, per-case / per-organ CSVs and the run log are in `outputs/retrain_run/`.

**v2's native numbers use the old upsampling** (`scipy.ndimage.zoom(order=0)`), which lands predictions about one native pixel off the dataset's 224² grid and caps a perfect prediction at 94.72 mean Dice (97.09 with the fix, measured on the training labels). They are therefore underestimated; v3 and later use `eval3d.native_index`.

| Row | Model | Train vols | Input | Selection | Native Dice | Native HD95 (vox) | 224² Dice | 224² HD95 (vox) |
|---|---|---|---|---|---|---|---|---|
| 1 / **2** | **final18** (v2 headline) | 18 | 3 adjacent slices | last epoch (150) | **78.28 ± 7.90** | 30.95 ± 31.65 | 79.96 ± 8.12 | 15.19 ± 15.36 |
| 3 | dev2d | 15 | replicated | last epoch | 76.85 ± 9.55 | 33.28 | 78.42 | 16.62 |
| 4 | dev2d | 15 | replicated | best held-out (ep 60) | 76.81 ± 9.61 | 35.09 | 78.12 | 17.86 |
| 5 | dev3s | 15 | 3 adjacent slices | last epoch | 77.15 ± 8.49 | 25.92 | 78.80 | 12.86 |
| 6 | dev3s | 15 | 3 adjacent slices | best held-out (ep 55) | 77.08 ± 8.59 | 26.85 | 78.40 | 13.00 |
| 7 | old epoch 214 (reference, test-selected) | 18 | replicated | best test Dice | 71.89 ± 10.74 | 42.13 | 73.38 | 19.97 |
| 8 | old epoch 302 (reference, test-selected) | 18 | replicated | best test Dice | 72.25 ± 11.63 | 37.77 | 73.63 | 18.71 |

Rows 1 and 2 are identical: the held-out post-processing choice was `base` (none). ± = std of per-case means over the
12 test volumes (ddof=1).

Headline per-organ Dice (native): Aorta 85.78 · Gallbladder 59.22 · Left Kidney 81.95 · Right Kidney 74.31 ·
Liver 94.57 · Pancreas 64.99 · Spleen 84.77 · Stomach 80.65.

Native-Dice margins of the v2 headline (old scorer): +1.43 vs U-Net (76.85), +0.80 vs TransUNet (77.48), −0.85 vs
Swin-Unet (79.13), −5.20 vs Swin UNETR (83.48; an unsourced 80.20 was used at the time).

**Known failure (fixed in §3.1.2): left/right kidney swaps.** In 6 of the 12 test cases at least one kidney has HD95 of 117–191 vox
(roughly the distance between the two kidneys), and case0003, case0008 and case0029 lose most of their kidney Dice
(e.g. case0008 right kidney 6.97). The cause is the training augmentation: random horizontal / vertical flips mirror
the anatomy while the left / right kidney labels stay put, so the model cannot use body side to tell the kidneys apart.

### 3.1.2 Clean retrain v3: training without mirror flips (2026-11-04; superseded by §3.1.3)

`SynapseSliceDataset(mirror_flips=False)` skips the random horizontal / vertical flips and keeps the 90° rotations;
nothing else in the recipe or protocol changes (introduced in commit `e307062`). Native scoring uses the fixed
upsampling (`eval3d.native_index`, commit `d52f3a9`). Test scoring runs the per-case HD95 in parallel and scores row 2
only once when it equals row 1.

Kaggle T4, `AsymPT_Workflow.ipynb` with `asympt` at commit `38db91e`, Drive folder `Retrain_v3_noflip_150ep`,
finished 2026-11-04 in one 10.2 h session. Same protocol and recipe as v2 except `MIRROR_FLIPS = False` (90° rotations
kept). Frozen choice (held-out volumes case0033 / case0031 / case0010 only): 3 adjacent slices (dev3s held-out Dice
83.69 vs dev2d 82.96), no post-processing (held-out Dice: base 83.69 > cc_frac_0.2 83.31 > selective_lcc 82.68 >
lcc 82.39). 12 test volumes, scored once. CSVs and log: `outputs/retrain_run_v3/`; executed notebook:
`runs/AsymPT_Workflow_v3_executed.ipynb`.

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

> [!IMPORTANT]
> The kidney-swap finding came from the v2 **test** results, so v3 is reported whatever its test score, with v2 and
> the reason for the change disclosed in the paper. Picking whichever of v2 / v3 scores higher on the test set would
> be test-set selection.

### 3.1.3 Final results: v4 (upright training) and 336² input (2026-11-06; reported)

`AsymPT_Orientation_Resolution.ipynb` with `asympt` at commit `b0509a4`. Same protocol and recipe as v3 (§3.1.2), two
changes each tested against v3:

1. **Upright training (v4).** `SynapseSliceDataset(rot90=False, small_rotation_deg=20)`: no random 90° rotations,
   small rotations of up to ±20° instead. Decision rule fixed before training, on the held-out volumes only
   (case0033 / case0031 / case0010): adopt it if a 15-volume model trained this way beats v3's dev3s by at least 0.5
   mean held-out Dice over epochs 135–150. Result 85.26 vs 83.76 (+1.50): promoted, so the final 18-volume model
   trained upright (v4) is the headline (`outputs/orientation_resolution/orientation_choice.json`).
2. **336² input.** Same network (20,129,745 parameters; 67.70 GFLOPs instead of 30.01), upright augmentation, batch 12
   (`r336_setup.json`). Reported as a separate row whatever its score; never a headline candidate.

Training: Colab T4 sessions resumed through Google Drive; executed notebooks of every session in `runs/`
(`runs/MANIFEST.md`). Test scoring: once, on Kaggle (CPU), with v3 re-scored as a check (81.41 / 82.04, identical to
§3.1.2). All models: last epoch (150), EMA weights, single forward pass, no TTA. CSVs and logs:
`outputs/orientation_resolution/`.

| Model | Input | Augmentation | Native Dice | Native HD95 (vox) | Model-grid Dice | Model-grid HD95 (vox) |
|---|---|---|---|---|---|---|
| v3 (§3.1.2, re-scored) | 224² | 90° rotations | 81.41 ± 4.94 | 15.52 ± 21.82 | 82.04 ± 5.01 | 8.46 ± 11.34 |
| **v4 (headline)** | 224² | upright | **82.31 ± 5.64** | 7.97 ± 6.65 | 83.06 ± 5.70 | 4.58 ± 4.11 |
| 336² (separate row) | 336² | upright | 83.62 ± 6.04 | 9.35 ± 8.08 | 83.97 ± 6.04 | 7.14 ± 6.10 |

Model grid = 224² for v3 / v4, 336² for the 336² model. ± = std of per-case means over the 12 test volumes (ddof=1).

Paired per-case differences in native Dice (`paired_effects.csv`): upright vs v3 **+0.90** (paired SE 0.34; 10 of 12
cases improved); 336² vs 224² with the same augmentation **+1.31** (SE 0.30; 11 of 12 improved).

| Native Dice | Aorta | Gallbladder | L. Kidney | R. Kidney | Liver | Pancreas | Spleen | Stomach |
|---|---|---|---|---|---|---|---|---|
| v3 | 88.95 | 56.49 | 89.73 | 86.08 | 95.05 | 67.15 | 87.60 | 80.21 |
| **v4** | 88.11 | 60.79 | 88.39 | 84.31 | 95.24 | 70.25 | 88.06 | 83.33 |
| 336² | 90.79 | 61.77 | 89.34 | 85.40 | 95.98 | 73.01 | 89.11 | 83.56 |

Native-Dice margins (`margins.csv`): v4 +5.46 vs U-Net, +4.83 vs TransUNet, +3.96 vs UNETR, +3.18 vs Swin-Unet, +0.35
vs MISSFormer, −1.17 vs Swin UNETR; 336² +1.66 vs MISSFormer, +0.14 vs Swin UNETR. Both stay below LUCF-Net and MERIT;
336² is level with EMCAD (83.62 vs 83.63).

**Remaining failures (all three models):** case0008 kidneys (v4: Dice 39.7 / 9.5), gallbladder missed in case0035
(Dice 0), spleen in case0003 and case0032 (v4: Dice 62.0 / 54.2, HD95 65 / 72 vox).

> [!IMPORTANT]
> The upright change was decided on held-out training volumes before the test set was scored, and the 336² model was
> declared a separate row in advance. Neither choice depended on test results.

---

### 3.2 Historical Dev Run v6 Details (slice-pooled metric, superseded; executed in `AsymPT_Workflow.ipynb`)

- **Execution Environment:** Kaggle, NVIDIA Tesla T4 GPU (15.64 GB VRAM)
- **Model Checkpoint:** `best_model_epoch_128.pth` (Resumed and evaluated on 1,568 validation slices from `test_vol_h5`)
- **Training Protocol:** Single-Cycle `CosineAnnealingLR` (`T_max=335`, $\eta_{\text{min}}=1\times 10^{-5}$), 15-epoch warmup, soft square-root frequency weighting (`[0.7, 2.0]`), dynamic boundary loss ($w=0.5$), deeper Swin bottleneck (6 blocks), and EMA ($\beta=0.999$)
- **Peak Validation Performance:** **Mean Dice: 88.44% (0.884357)** (Early stopped at epoch 178 / 350)
- **Reference:** [`AsymPT_Workflow.ipynb: Cell 20, 23, 24, 29`](../AsymPT_Workflow.ipynb)

#### Per-Class Breakdown (slice-pooled, inflated — historical record only):
| Class Index | Organ Target | Measured Dice Score (dev run v6) | Dev run v3 | Delta / Progress |
| :---: | :--- | :---: | :---: | :---: |
| 0 | Background | **99.51%** (`0.995139`) | 99.45% | +0.06 pp |
| 1 | Aorta | **87.18%** (`0.871786`) | 87.59% | -0.41 pp |
| 2 | Gallbladder | **92.06%** (`0.920630`) | 92.02% | +0.04 pp |
| 3 | Left Kidney | **89.95%** (`0.899462`) | 89.63% | +0.32 pp |
| 4 | Right Kidney | **90.35%** (`0.903509`) | 88.90% | **+1.45 pp** |
| 5 | Liver | **88.11%** (`0.881067`) | 88.07% | +0.04 pp |
| 6 | Pancreas | **85.32%** (`0.853193`) | 83.93% | **+1.39 pp** |
| 7 | Spleen | **88.91%** (`0.889140`) | 88.04% | **+0.87 pp** |
| 8 | Stomach | **85.61%** (`0.856072`) | 84.87% | **+0.74 pp** |
| — | **Mean (Excl. Background)** | **88.44%** (`0.884357`) | **87.88%** | **+0.56 pp** |

---

### 3.3 Iterative Run & Ablation Trajectory

As documented across development runs ([`AsymPT_Workflow.ipynb: Cell 29`](../AsymPT_Workflow.ipynb), [`docs/TECHNICAL_DIARY.md`](../docs/TECHNICAL_DIARY.md)):

| Dev Run | Best "Val" Dice (slice-pooled, on the test volumes) | Best Epoch | Configuration Highlights | Primary Bottleneck / Fix |
| :--- | :---: | :---: | :--- | :--- |
| **dev v1 Baseline** | 80–82% | — | Baseline hybrid block + standard CE/Dice | High boundary variance |
| **dev v3 Milestone** | 87.88% | 169 / 219 | AdamW 3e-4, warmup 10, deep supervision | Hard Gallbladder boundary errors |
| **dev v4 Run** | 87.41% | 115 / 200 | Tight early stopping (`patience=20`) | Premature early stopping before recovery |
| **dev v5 Run** | 86.18% | 159 / 300 | Heavy linear class weighting (`[0.3, 5.0]`), 120-ep warm restarts | Liver penalization (0.3x) & restart shock |
| **dev v6 Run** | **88.44%** | **128 / 178** | Single-cycle cosine, soft sqrt weights (`[0.7, 2.0]`), boundary loss 0.5, EMA | **Recovered Pancreas (85.3%), Right Kidney (90.4%), Gallbladder (92.1%), Liver (88.1%)** |

---

## 4. Error Analysis & Multi-Panel Visualization: [`asympt/utils/visualization.py`](../asympt/utils/visualization.py)

[`visualize_predictions_grid`](../asympt/utils/visualization.py#L339-L483) automatically sorts test slices by anatomical complexity and produces a 4-column diagnostic breakdown:

```
Row (Informative Slice):
┌──────────────┬──────────────────┬──────────────────────┬──────────────────────┐
│ Column 1     │ Column 2         │ Column 3             │ Column 4             │
│ Raw CT Input │ Ground Truth Mask│ Prediction (w/ Dice) │ Pixel-Level Error Map│
│ (Grayscale)  │ (Organ Colormap) │ (Organ Colormap)     │ (Decomposed Overlay) │
└──────────────┴──────────────────┴──────────────────────┴──────────────────────┘
```

### Pixel-Level Error Map Color Decomposition ([`asympt/utils/visualization.py`](../asympt/utils/visualization.py)):
* 🟢 **Green (`[0, 1, 0, 0.4]`):** True Positive foreground agreement ($\mathbf{P} = \mathbf{G} > 0$).
* 🔴 **Red (`[1, 0, 0, 0.6]`):** False Negative under-segmentation ($\mathbf{P} = 0, \mathbf{G} > 0$).
* 🟡 **Yellow (`[1, 1, 0, 0.6]`):** False Positive over-segmentation ($\mathbf{P} > 0, \mathbf{G} = 0$).
* 🟠 **Orange (`[1, 0.5, 0, 0.6]`):** Inter-organ misclassification ($\mathbf{P} \ne \mathbf{G}, \mathbf{P} > 0, \mathbf{G} > 0$).

---

## 5. Evaluation Script Usage: [`evaluate.py`](../evaluate.py)

```bash
# a checkpoint from train.py; for a release file (EMA already applied) pass --no-use_ema instead of --use_ema
python evaluate.py \
  --checkpoint outputs/best_model.pth \
  --data_dir ./data/synapse \
  --split test \
  --output_dir ./eval_results \
  --use_ema \
  --save_predictions
```

Scores with `asympt/utils/eval3d.py` (single-pass `model(x)`, no TTA; per-case 3D Dice in % and HD95 in voxels, at 224² via `score()` and at the native 512² label grid via `score_native()`). Optional: `--input rep|adj3`, `--post <variant>`, `--no-use_ema`.

### Output Artifacts:
- `summary.csv`: One row per resolution (`224`, `native`): headline Dice / HD95 (vox) with std over cases, plus per-organ means.
- `per_case_224.csv`, `per_case_native.csv`: Per-case, per-organ Dice and HD95 (vox).
- `predictions/`: Predicted label volumes `<case>.npy` (with `--save_predictions`).
