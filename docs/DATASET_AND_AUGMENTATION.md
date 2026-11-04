# AsymPT: Dataset & Augmentation Pipeline

This document provides complete documentation for dataset processing, intensity normalization, high-throughput RAM caching, and medical data augmentations in **AsymPT**.

---

## 1. Synapse Multi-Organ Dataset Specification

The primary benchmark dataset is the **Synapse Multi-Atlas Segmentation Challenge** dataset, containing 30 clinical abdominal CT scans (2,211 axial slices for training, 12 volumes for testing).

### 1.1 Class Mapping Definition (`num_classes=9`)
Defined in [`asympt/datasets/synapse.py:L43-L60`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/datasets/synapse.py#L43-L60), [`evaluate.py:L76-L80`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/evaluate.py#L76-L80), and [`configs/config.yaml:L74-L85`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/configs/config.yaml#L74-L85):

| Index | Organ Target | Hex Color Code | Color Identifier |
| :--- | :--- | :--- | :--- |
| **0** | Background | `#000000` | Black |
| **1** | Aorta | `#FF0000` | Red |
| **2** | Gallbladder | `#00FF00` | Green |
| **3** | Left Kidney | `#0000FF` | Blue |
| **4** | Right Kidney | `#FFFF00` | Yellow |
| **5** | Liver | `#FF00FF` | Magenta |
| **6** | Pancreas | `#00FFFF` | Cyan |
| **7** | Spleen | `#FF8000` | Orange |
| **8** | Stomach | `#8000FF` | Purple |

---

## 2. Intensity Normalization & Preprocessing

CT images have native intensities measured in Hounsfield Units (HU). Preprocessing steps implemented in [`asympt/datasets/synapse.py:L178-L208`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/datasets/synapse.py#L178-L208) and [`asympt/datasets/synapse.py:L316-L345`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/datasets/synapse.py#L316-L345):

1. **Hounsfield Unit (HU) Window Clamping:**
   $$I_{\text{clipped}} = \text{clip}(I, -1000, 1000)$$
   Restricts the intensity range to standard soft tissue and bone ranges.
2. **Z-Score Standardization:**
   $$Z = \frac{I_{\text{clipped}} - \mu}{\sigma + 10^{-8}}$$
   Produces zero-mean, unit-variance input distributions suitable for gradient descent.
3. **Channel Expansion for Pretrained Encoders:**
   $$I_{\text{3ch}} = \text{repeat}(Z, 3, 1, 1)$$
   Expands single-channel grayscale CT slices to 3 identical RGB channels to match ImageNet pre-training dimensions.
4. **Spatial Resizing:**
   - Image slices resized to $224\times 224$ via **Bilinear Interpolation** (`scipy.ndimage.zoom(..., order=1)` or `torch.nn.functional.interpolate(..., mode='bilinear')`).
   - Label masks resized to $224\times 224$ via **Nearest-Neighbor Interpolation** (`order=0` or `mode='nearest'`) to preserve discrete integer class indices.

---

## 3. High-Throughput RAM-Caching: [`CachedSynapseDataset`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/datasets/synapse.py#L251-L392)

### 3.1 Problem Diagnosis
On cloud GPUs (Kaggle/Colab with 2–4 vCPUs), standard dataset loaders repeatedly open `.h5`/`.npz` files from disk, execute CPU-bound `scipy.ndimage.zoom`, and apply CPU displacement fields on every `__getitem__` call. This caused severe CPU bottlenecks:
- GPU utilization dropped to **35–40%**.
- Epoch duration was **~3.2 minutes** (preventing 250+ epoch convergence within session limits).

### 3.2 Solution Implementation
`CachedSynapseDataset` pre-processes the entire dataset into RAM during initialization:
- All 2,211 training slices are loaded, windowed, resized, normalized, and converted to `torch.Tensor` during `__init__` ([`asympt/datasets/synapse.py:L284-L345`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/datasets/synapse.py#L284-L345)).
- `__getitem__` performs fast in-memory tensor cloning and tensor-based GPU/CPU augmentations ([`asympt/datasets/synapse.py:L349-L369`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/datasets/synapse.py#L349-L369)).
- GPU utilization increased to **$>95\%$**, speeding up training by **~3.5×**.

---

## 4. Advanced Medical Augmentation Suite: [`asympt/utils/augmentation.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/augmentation.py)

To close the generalization gap (train Dice ~96% vs. val Dice ~88%) without distorting true anatomical topology, AsymPT uses a dedicated 4-stage pipeline:

```
Raw Cached Slice (Image, Label)
               │
               ▼
┌─────────────────────────────────────────┐
│ 1. Elastic Deformation (p = 0.3)        │
│ [asympt/utils/augmentation.py:L22-L83]         │
│ - Low-res (H/8 × W/8) displacement field│
│ - Interpolated bilinear grid sampling   │
└──────────────────────┬──────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────┐
│ 2. Random Scale & Crop (p = 0.5)        │
│ [asympt/utils/augmentation.py:L86-L147]        │
│ - Scale range: 0.8× to 1.2×             │
│ - Random crop, or min-value padding     │
└──────────────────────┬──────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────┐
│ 3. Spatial & Intensity Transforms       │
│ [asympt/utils/augmentation.py:L223-L257]       │
│ - Horizontal & vertical flips (p = 0.5) │
│ - 90° rotations (k ∈ {0, 1, 2, 3})      │
│ - Brightness/contrast jitter (±10%)     │
│ - Gaussian noise & Gaussian blur        │
└──────────────────────┬──────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────┐
│ 4. Cutout / Random Erasing (p = 0.3)    │
│ [asympt/utils/augmentation.py:L150-L190]       │
│ - 1 rectangular hole (5–15% image size) │
│ - Zeroed in image only; label untouched │
└──────────────────────┬──────────────────┘
                       │
                       ▼
    Augmented Training Pair (Image, Label)
```

> **Mirror flips and the kidneys.** Horizontal / vertical flips are reflections: they mirror the anatomy while the
> Left Kidney / Right Kidney labels stay put, so a flipped slice teaches the model that body side does not identify
> the kidney. The clean retrain v2 showed left/right kidney swaps on the test set for this reason (see
> `docs/EVALUATION_AND_BENCHMARKS.md` §3.1.1). The slice dataset used by `AsymPT_Workflow.ipynb`
> (`asympt/datasets/slice_dataset.py`, `SynapseSliceDataset.augment_pair`) therefore has `mirror_flips=True|False`;
> the v3 run uses `False`, which keeps the 90° rotations (they do not mirror). The default stays `True`, and the
> separate pipeline in `asympt/utils/augmentation.py` (used by `train.py`) still flips.
>
> **Upright training (experiment, `AsymPT_Orientation_Resolution.ipynb`).** Test slices are always upright, while the
> 90° rotations turn 3 of 4 training slices to 90° / 180° / 270°. `rot90=False` keeps training slices upright, and
> `small_rotation_deg=d` adds a rotation by U(−d, d) degrees with probability 0.5 (image bilinear with each channel's
> minimum as fill, label nearest with background fill; d = 20 as in TransUNet's `random_rotate`). The defaults
> (`rot90=True`, `small_rotation_deg=0`) reproduce the v3 augmentation exactly, random draws included.

### 4.1 Fast Coarse-Grid Elastic Deformation
- **Function:** [`elastic_deformation(image, label, alpha=8.0, grid_size=6, p=0.3)`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/augmentation.py)
- **Method:** Draws displacements uniform in $[-\alpha, \alpha]$ pixels ($\alpha = 8$) on a coarse $6\times 6$ control grid and upsamples them bicubically to $(224\times 224)$, so neighbouring pixels move together (no tearing). Applied to images via bilinear grid sampling and to labels via nearest-neighbor grid sampling.

### 4.2 Random Scale & Crop
- **Function:** [`random_scale_crop(image, label, scale_range=(0.8, 1.2), p=0.5)`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/augmentation.py#L86-L147)
- **Method:** Resizes $(H, W)$ by scale factor $s \in [0.8, 1.2]$. For $s \ge 1.0$, a random $224\times 224$ crop is extracted; for $s < 1.0$, the shrunken slice is placed at a random offset on a canvas filled with each channel's minimum (air; the input is z-scored, so 0 would be mid-grey tissue) and background label.

### 4.3 Cutout (Random Erasing)
- **Function:** [`cutout(image, label, num_holes=1, hole_size_range=(0.05, 0.15), p=0.3)`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/augmentation.py#L150-L190)
- **Method:** Selects a random rectangle occupying 5–15% of the slice and sets image pixels to zero. The target label mask is left completely intact, forcing the network to predict occluded organ segments based on global anatomical relationships.

### 4.4 Master Orchestrator
- **Function:** [`apply_augmentation_pipeline(image, label, enable_elastic=True, enable_scale_crop=True, enable_cutout=True, enable_basic=True)`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/augmentation.py#L192-L264).
