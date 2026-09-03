# AsymPT: Dataset & Augmentation Pipeline

This document provides complete documentation for dataset processing, intensity normalization, high-throughput RAM caching, and medical data augmentations in **AsymPT**.

---

## 1. Synapse Multi-Organ Dataset Specification

The primary benchmark dataset is the **Synapse Multi-Atlas Segmentation Challenge** dataset, containing 30 clinical abdominal CT scans (2,211 axial slices for training, 12 volumes for testing).

### 1.1 Class Mapping Definition (`num_classes=9`)
Defined in [`datasets/synapse.py:L43-L60`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/datasets/synapse.py#L43-L60), [`evaluate.py:L76-L80`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/evaluate.py#L76-L80), and [`configs/config.yaml:L74-L85`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/configs/config.yaml#L74-L85):

| Index | Organ Target | Hex Color Code | Color Identifier |
| :--- | :--- | :--- | :--- |
| **0** | Background | `#000000` | Black |
| **1** | Spleen | `#FF0000` | Red |
| **2** | Right Kidney | `#00FF00` | Green |
| **3** | Left Kidney | `#0000FF` | Blue |
| **4** | Gallbladder | `#FFFF00` | Yellow |
| **5** | Esophagus | `#FF00FF` | Magenta |
| **6** | Liver | `#00FFFF` | Cyan |
| **7** | Stomach | `#FF8000` | Orange |
| **8** | Aorta | `#8000FF` | Purple |

---

## 2. Intensity Normalization & Preprocessing

CT images have native intensities measured in Hounsfield Units (HU). Preprocessing steps implemented in [`datasets/synapse.py:L178-L208`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/datasets/synapse.py#L178-L208) and [`datasets/synapse.py:L316-L345`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/datasets/synapse.py#L316-L345):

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

## 3. High-Throughput RAM-Caching: [`CachedSynapseDataset`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/datasets/synapse.py#L251-L392)

### 3.1 Problem Diagnosis
On cloud GPUs (Kaggle/Colab with 2–4 vCPUs), standard dataset loaders repeatedly open `.h5`/`.npz` files from disk, execute CPU-bound `scipy.ndimage.zoom`, and apply CPU displacement fields on every `__getitem__` call. This caused severe CPU bottlenecks:
- GPU utilization dropped to **35–40%**.
- Epoch duration was **~3.2 minutes** (preventing 250+ epoch convergence within session limits).

### 3.2 Solution Implementation
`CachedSynapseDataset` pre-processes the entire dataset into RAM during initialization:
- All 2,211 training slices are loaded, windowed, resized, normalized, and converted to `torch.Tensor` during `__init__` ([`datasets/synapse.py:L284-L345`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/datasets/synapse.py#L284-L345)).
- `__getitem__` performs fast in-memory tensor cloning and tensor-based GPU/CPU augmentations ([`datasets/synapse.py:L349-L369`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/datasets/synapse.py#L349-L369)).
- GPU utilization increased to **$>95\%$**, speeding up training by **~3.5×**.

---

## 4. Advanced Medical Augmentation Suite: [`utils/augmentation.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/utils/augmentation.py)

To close the generalization gap (train Dice ~96% vs. val Dice ~88%) without distorting true anatomical topology, AsymPT uses a dedicated 4-stage pipeline:

```
Raw Cached Slice (Image, Label)
               │
               ▼
┌─────────────────────────────────────────┐
│ 1. Elastic Deformation (p = 0.3)        │
│ [utils/augmentation.py:L22-L83]         │
│ - Low-res (H/8 × W/8) displacement field│
│ - Interpolated bilinear grid sampling   │
└──────────────────────┬──────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────┐
│ 2. Random Scale & Crop (p = 0.5)        │
│ [utils/augmentation.py:L86-L147]        │
│ - Scale range: 0.8× to 1.2×             │
│ - Random cropping or zero padding       │
└──────────────────────┬──────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────┐
│ 3. Spatial & Intensity Transforms       │
│ [utils/augmentation.py:L223-L257]       │
│ - Horizontal & vertical flips (p = 0.5) │
│ - 90° rotations (k ∈ {0, 1, 2, 3})      │
│ - Brightness/contrast jitter (±10%)     │
│ - Gaussian noise & Gaussian blur        │
└──────────────────────┬──────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────┐
│ 4. Cutout / Random Erasing (p = 0.3)    │
│ [utils/augmentation.py:L150-L190]       │
│ - 1 rectangular hole (5–15% image size) │
│ - Zeroed in image only; label untouched │
└──────────────────────┬──────────────────┘
                       │
                       ▼
    Augmented Training Pair (Image, Label)
```

### 4.1 Fast Coarse-Grid Elastic Deformation
- **Function:** [`elastic_deformation(image, label, alpha=50.0, sigma=5.0, p=0.3)`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/utils/augmentation.py#L22-L83)
- **Method:** Generates a random displacement field $(\Delta x, \Delta y)$ on a coarse grid ($28\times 28$, `grid_size = max(h // 8, 4)`), upsampled to $(224\times 224)$ via bilinear interpolation. Applied to images via bilinear grid sampling and to labels via nearest-neighbor grid sampling.

### 4.2 Random Scale & Crop
- **Function:** [`random_scale_crop(image, label, scale_range=(0.8, 1.2), p=0.5)`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/utils/augmentation.py#L86-L147)
- **Method:** Resizes $(H, W)$ by scale factor $s \in [0.8, 1.2]$. For $s \ge 1.0$, a random $224\times 224$ crop is extracted; for $s < 1.0$, zero-padding is centered around the image.

### 4.3 Cutout (Random Erasing)
- **Function:** [`cutout(image, label, num_holes=1, hole_size_range=(0.05, 0.15), p=0.3)`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/utils/augmentation.py#L150-L190)
- **Method:** Selects a random rectangle occupying 5–15% of the slice and sets image pixels to zero. The target label mask is left completely intact, forcing the network to predict occluded organ segments based on global anatomical relationships.

### 4.4 Master Orchestrator
- **Function:** [`apply_augmentation_pipeline(image, label, enable_elastic=True, enable_scale_crop=True, enable_cutout=True, enable_basic=True)`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/utils/augmentation.py#L192-L264).
