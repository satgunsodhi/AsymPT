# AsymPT: Evaluation Protocols & Benchmark Results

This document defines the evaluation standards, mathematical formulation of metrics, baseline comparative performance, error analysis methods, and academic research constraints for **AsymPT**.

---

## 1. 🚫 Strict Academic Research Rule: Zero Test-Time Augmentation (TTA)

> [!IMPORTANT]
> **Academic Benchmark Standard Compliance**  
> AsymPT is an academic research project evaluating architectural and loss contributions against standard medical segmentation baselines (TransUNet, SwinUNETR, nnU-Net, MISSFormer).
> 
> 1. **Zero TTA Policy ([`AGENTS.md:L1-L14`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/AGENTS.md#L1-L14)):**
>    - **NEVER** enable or report metrics using Test-Time Augmentation (`--tta`, `predict_with_tta`, horizontal/vertical flip averaging, or multi-scale TTA).
>    - All validation metrics, test scores, and reported benchmark results must reflect **single-pass, unaugmented inference** (`model(x)`).
> 2. **Scientific Rationale:**
>    - Post-hoc TTA smoothing artificially boosts Dice scores by +0.5–1.0 pp, violating fair comparability against published single-forward-pass benchmark standards.

---

## 2. Evaluation Metrics Formulation: [`utils/metrics.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/utils/metrics.py)

### 2.1 Dice Similarity Coefficient (DSC)
Measures the volumetric spatial overlap between the binary prediction mask $\mathbf{P}_c$ and ground truth mask $\mathbf{G}_c$ for each class $c \in \{1, \dots, K-1\}$ (excluding background):

$$\text{DSC}(\mathbf{P}_c, \mathbf{G}_c) = \frac{2 |\mathbf{P}_c \cap \mathbf{G}_c|}{|\mathbf{P}_c| + |\mathbf{G}_c| + \epsilon}$$

- **Implementation:** [`compute_dice_coefficient`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/utils/metrics.py#L17-L45).
- **Mean Dice:** $\text{mDice} = \frac{1}{K-1} \sum_{c=1}^{K-1} \text{DSC}(\mathbf{P}_c, \mathbf{G}_c)$.

### 2.2 95th-Percentile Hausdorff Distance (HD95)
Measures the 95th percentile distance between the predicted boundary surface $\partial \mathbf{P}_c$ and true boundary surface $\partial \mathbf{G}_c$:

$$\text{HD95}(\mathbf{P}_c, \mathbf{G}_c) = \max\left( \mathcal{P}_{95}\left( \min_{y \in \partial \mathbf{G}_c} \|x - y\| \right), \; \mathcal{P}_{95}\left( \min_{x \in \partial \mathbf{P}_c} \|y - x\| \right) \right)$$

- **Implementation:** [`compute_hausdorff_95`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/utils/metrics.py#L47-L97) computes exact Euclidean distance transforms on surface boundary difference masks using `scipy.ndimage.distance_transform_edt`.

### 2.3 Non-Empty Foreground Filtering
During 3D CT volume evaluation, non-organ slices (pure background) are handled appropriately to prevent $0/0$ anomalies distorting anatomical averages ([`utils/visualization.py:L299-L334`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/utils/visualization.py#L299-L334), [`docs/TECHNICAL_DIARY.md:L93-L107`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/docs/TECHNICAL_DIARY.md#L93-L107)).

---

## 3. Synapse Multi-Organ Benchmark Results

### 3.1 Comparison with Published State-of-the-Art
Evaluated on the Synapse Multi-Organ Abdominal CT dataset (8 foreground organ classes, standard benchmark protocol, single-pass inference) ([`README.md:L42-L51`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/README.md#L42-L51)):

| Architecture | Mean Dice (mDSC) | HD95 (mm) | Parameters | FLOPs | VRAM Footprint |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **U-Net** (Ronneberger et al., 2015) | 76.85% | 39.70 | 31M | 58B | 6 GB |
| **TransUNet** (Chen et al., 2021) | 77.48% | 31.69 | 105M | 106B | 12 GB |
| **Swin-UNet** (Cao et al., 2021) | 79.13% | 21.55 | 27M | 5.9B | 4 GB |
| **AsymPT (Ours - Measured)** | **87.88%** | — | **~17.7M** | **28B** | **~8 GB** |

---

### 3.2 Per-Class Breakdown (Stable Benchmark Run)
- **Hardware:** Single NVIDIA Tesla T4 GPU (16 GB VRAM)
- **Epochs:** 219 epochs (early stopped, patience=50; best checkpoint at epoch 169)
- **Training Time:** ~10.7 hours
- **Reference:** [`README.md:L53-L73`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/README.md#L53-L73), [`docs/TECHNICAL_DIARY.md:L83-L109`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/docs/TECHNICAL_DIARY.md#L83-L109).

| Organ Target | Measured Dice Score |
| :--- | :--- |
| **Background** | 99.45% |
| **Spleen** | 87.59% |
| **Right Kidney** | 92.02% |
| **Left Kidney** | 89.63% |
| **Gallbladder** | 88.90% |
| **Esophagus** | 88.07% |
| **Liver** | 83.93% |
| **Stomach** | 88.04% |
| **Aorta** | 84.87% |
| **Mean (Excluding Background)** | **87.88%** |

---

## 4. Error Analysis & Multi-Panel Visualization: [`utils/visualization.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/utils/visualization.py)

[`visualize_predictions_grid`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/utils/visualization.py#L336-L481) automatically sorts test slices by anatomical complexity and produces a 4-column diagnostic breakdown:

```
Row (Informative Slice):
┌──────────────┬──────────────────┬──────────────────────┬──────────────────────┐
│ Column 1     │ Column 2         │ Column 3             │ Column 4             │
│ Raw CT Input │ Ground Truth Mask│ Prediction (w/ Dice) │ Pixel-Level Error Map│
│ (Grayscale)  │ (Organ Colormap) │ (Organ Colormap)     │ (Decomposed Overlay) │
└──────────────┴──────────────────┴──────────────────────┴──────────────────────┘
```

### Pixel-Level Error Map Color Decomposition ([`utils/visualization.py:L442-L459`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/utils/visualization.py#L442-L459)):
* 🟢 **Green (`[0, 1, 0, 0.4]`):** True Positive foreground agreement ($\mathbf{P} = \mathbf{G} > 0$).
* 🔴 **Red (`[1, 0, 0, 0.6]`):** False Negative under-segmentation ($\mathbf{P} = 0, \mathbf{G} > 0$).
* 🟡 **Yellow (`[1, 1, 0, 0.6]`):** False Positive over-segmentation ($\mathbf{P} > 0, \mathbf{G} = 0$).
* 🟠 **Orange (`[1, 0.5, 0, 0.6]`):** Inter-organ misclassification ($\mathbf{P} \ne \mathbf{G}, \mathbf{P} > 0, \mathbf{G} > 0$).

---

## 5. Evaluation Script Usage: [`evaluate.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/evaluate.py)

```bash
python evaluate.py \
  --checkpoint outputs/best_model.pth \
  --data_dir ./data/synapse \
  --split test \
  --output_dir ./eval_results \
  --use_ema \
  --save_predictions
```

### Output Artifacts:
- `per_sample_results.csv`: Per-slice and per-volume Dice/HD95 scores for all organs.
- `overall_metrics.txt`: Formatted table with mean Dice, mean HD95, and per-organ breakdowns.
- `predictions/`: Saved PNG multi-panel segmentation figures.
