# AsymPT: Complete API Reference

Comprehensive class, method, and function reference for all modules in the **AsymPT** codebase.

---

## 1. Models Package (`models/`)

### [`asympt/models/asympt.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/asympt.py)

#### `class AsymPT(nn.Module)` ([`asympt/models/asympt.py:L58-L306`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/asympt.py#L58-L306))
Master hybrid architecture for medical image segmentation.
- **Constructor (`__init__`) Parameters:**
  - `num_classes: int = 9`: Number of segmentation classes.
  - `pretrained: bool = True`: Whether to load ImageNet weights for EfficientNet-B3.
  - `encoder_channels: Optional[Dict[str, int]] = None`: Override channel dimensions.
  - `hybrid_out_channels: int = 128`: Number of channels output from parallel hybrid block.
  - `bottleneck_channels: int = 256`: Number of channels in the Swin bottleneck.
  - `decoder_channels: Optional[List[int]] = None`: Decoder channel progression (default: `[256, 128, 64, 32]`).
  - `use_deep_supervision: bool = True`: Enables auxiliary heads during training.
  - `dropout_rate: float = 0.1`: Dropout probability for regularization.
  - `img_size: int = 224`: Input spatial resolution.
  - `swin_num_blocks: int = 4`: Number of Swin Transformer blocks in the bottleneck.
- **Methods:**
  - `forward(x: torch.Tensor, return_features: bool = False) -> Dict[str, torch.Tensor]` ([`asympt/models/asympt.py:L234-L289`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/asympt.py#L234-L289)):
    Returns dictionary with `'seg'` (`[B, num_classes, H, W]`), `'ds1'`, `'ds2'` (if training & deep supervision), and optional feature maps.
  - `get_parameter_groups(base_lr: float = 1e-4, encoder_lr_scale: float = 0.1) -> List[Dict]` ([`asympt/models/asympt.py:L291-L305`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/asympt.py#L291-L305)):
    Separates encoder weights (`lr * encoder_lr_scale`) from other layers (`lr`).

#### `class AsymPTClassifier(AsymPT)` ([`asympt/models/asympt.py:L308-L342`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/asympt.py#L308-L342))
Variant adapting hybrid features for image-level classification.
- `forward(x: torch.Tensor) -> Dict[str, torch.Tensor]`: Returns `{'logits': [B, num_classes], 'gcv': [B, 256]}`.

#### `def count_parameters(model: nn.Module) -> Dict[str, int]` ([`asympt/models/asympt.py:L344-L359`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/asympt.py#L344-L359))
Returns total, trainable, and sub-module parameter counts.

---

### [`asympt/models/encoder.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/encoder.py)

#### `class EfficientNetEncoder(nn.Module)` ([`asympt/models/encoder.py:L21-L109`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/encoder.py#L21-L109))
- `__init__(pretrained: bool = True, freeze_stages: int = 0, out_indices: Tuple[int, ...] = (1, 2, 3, 4))`
- `forward(x: torch.Tensor) -> Dict[str, torch.Tensor]`: Returns `'f1'`, `'f2'`, `'f3'`, `'f4'`.
- `get_output_channels() -> Dict[str, int]`: Returns channel sizes `{f1: 32, f2: 48, f3: 136, f4: 384}`.

#### `class EncoderWithProjection(nn.Module)` ([`asympt/models/encoder.py:L111-L176`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/encoder.py#L111-L176))
Wraps `EfficientNetEncoder` with $1\times 1$ Conv-BN-SiLU layers to project features to target channel counts.

---

### [`asympt/models/parallel_hybrid_block.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/parallel_hybrid_block.py)

#### `class ParallelHybridBlock(nn.Module)` ([`asympt/models/parallel_hybrid_block.py:L229-L318`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/parallel_hybrid_block.py#L229-L318))
- `__init__(in_channels: int, out_channels: int, img_size: int = 28, num_heads: int = 4, window_size: int = 7, cnn_blocks: int = 2, trans_blocks: int = 2)`
- `forward(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]`:
  Returns `(fused, cnn_feat, trans_feat)` all with shape `[B, out_channels, H, W]`.

#### `class GatedFusion(nn.Module)` ([`asympt/models/parallel_hybrid_block.py:L172-L227`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/parallel_hybrid_block.py#L172-L227))
- `forward(cnn_feat: torch.Tensor, trans_feat: torch.Tensor) -> torch.Tensor`:
  Computes channel-wise gating attention $\mathbf{g} = \sigma(\text{MLP}(\text{GAP}([F_{\text{CNN}}; F_{\text{Trans}}]))) \in [0, 1]^{2C}$ and fuses features.

---

### [`asympt/models/dual_swin_block.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/dual_swin_block.py)

#### `class DualSwinBlock(nn.Module)` ([`asympt/models/dual_swin_block.py:L17-L140`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/dual_swin_block.py#L17-L140))
- `__init__(dim: int = 192, input_resolution: Tuple[int, int] = (14, 14), num_heads: int = 8, window_size: int = 7, num_blocks: int = 4, mlp_ratio: float = 4.0, drop_path: float = 0.1, output_gcv: bool = True)`
- `forward(x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]`:
  Returns `(features [B, C, 14, 14], gcv [B, C])`.

#### `class GlobalContextInjector(nn.Module)` ([`asympt/models/dual_swin_block.py:L142-L219`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/dual_swin_block.py#L142-L219))
- `forward(features: torch.Tensor, gcv: torch.Tensor) -> torch.Tensor`:
  Applies FiLM scaling: $F \odot \sigma(\mathbf{W}_\gamma \text{GCV}) + \tanh(\mathbf{W}_\beta \text{GCV})$.

---

### [`asympt/models/decoder.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/decoder.py)

#### `class AFNetDecoder(nn.Module)` ([`asympt/models/decoder.py:L227-L392`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/decoder.py#L227-L392))
- `__init__(encoder_channels: Dict[str, int], hybrid_channels: int = 128, bottleneck_channels: int = 256, decoder_channels: List[int] = [256, 128, 64, 32], num_classes: int = 9, use_attention: bool = True, gcv_dim: Optional[int] = None, skip_112_channels: int = 0)`
- `forward(bottleneck_features, skip_hybrid, skip_encoder, gcv=None, skip_112=None, return_deep_supervision=False) -> Dict[str, torch.Tensor]`:
  Returns `{'seg': [B, 9, 224, 224], 'ds1': ..., 'ds2': ...}`.

#### `class AttentionGate(nn.Module)` ([`asympt/models/decoder.py:L77-L147`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/decoder.py#L77-L147))
- `forward(gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor`:
  Weights skip connections via spatial gating attention $\boldsymbol{\psi} \in [0, 1]$.

---

## 2. Datasets Package (`asympt/datasets/`)

### [`asympt/datasets/synapse.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/datasets/synapse.py)

- `CLASSES: Dict[int, str]`, `NUM_CLASSES = 9`: Synapse class names (background + 8 organs).

#### `class CachedSynapseDataset(Dataset)`
High-performance in-memory RAM cached dataset used by `train.py`. Raises `FileNotFoundError` when `data_dir` holds no `.h5` / `.npz` files.
- `__init__(data_dir: str, img_size: int = 224, augment: bool = False, use_advanced_augmentation: bool = True)`
- `__getitem__(idx) -> {'image': [3, H, W], 'label': [H, W], 'case': str, 'slice': int}`

### [`asympt/datasets/slice_dataset.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/datasets/slice_dataset.py)
- `class SynapseSliceDataset(Dataset)`: RAM-cached slices used by the notebooks; `augment_pair()` applies one spatial/intensity transform to a whole channel stack; `without_augmentation()` returns an un-augmented view sharing the cache.
- `class Adj3(Dataset)`: 3 adjacent slices (z-1, z, z+1) of the same case as channels, clamped at the volume ends.
- `pick_val_cases(ds, n=3, seed=42, required_organs=(2, 3, 4, 6))`: held-out case draw; `case_to_indices(ds)`; `seed_worker(worker_id)`.

---

## 3. Utilities Package (`asympt/utils/`)

### [`asympt/utils/losses.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py)
- `class DiceLoss(nn.Module)` ([`asympt/utils/losses.py:L18-L82`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py#L18-L82)): Soft Dice loss for multi-class segmentation.
- `class FocalLoss(nn.Module)` ([`asympt/utils/losses.py:L84-L138`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py#L84-L138)): Multi-class focal loss for hard negatives.
- `class BoundaryLoss(nn.Module)` ([`asympt/utils/losses.py:L140-L259`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py#L140-L259)): Distance-transform boundary awareness loss.
- `class CombinedLoss(nn.Module)` ([`asympt/utils/losses.py:L261-L353`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py#L261-L353)): Master loss combining Dice, CE with label smoothing, Focal, and Boundary.
- `class DeepSupervisionLoss(nn.Module)` ([`asympt/utils/losses.py:L355-L419`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py#L355-L419)): Multi-scale loss wrapper with weights `[1.0, 0.4, 0.2]`.
- `def compute_boundary_warmup_scale(epoch: int, warmup_start: int = 0, warmup_end: int = 50) -> float` ([`asympt/utils/losses.py:L421-L439`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py#L421-L439)).

### [`asympt/utils/metrics.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/metrics.py)
- `def compute_dice_coefficient(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-5) -> float` ([`asympt/utils/metrics.py:L17-L45`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/metrics.py#L17-L45)).
- `def compute_hausdorff_95(pred: np.ndarray, target: np.ndarray) -> float`: same definition as `medpy.metric.binary.hd95` (no spacing).
- `class SegmentationMetrics(num_classes, class_names=None, include_background=False, compute_hd95=True)`: slice-level running accumulator, used only to monitor training. Reported numbers come from `eval3d`.

### [`asympt/utils/eval3d.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/eval3d.py)
The single evaluation protocol (single-pass `model(x)`, no TTA, per-case 3D Dice % / HD95 vox, organs 1–8).
- `predict_cases(model, loader, device) -> (P, G)`: per-case `(Z, H, W)` prediction / label volumes.
- `score(P, G, post=None) -> dict`: headline `dice`, `dice_std`, `hd95`, `hd95_std`, per-organ and per-case arrays.
- `load_native_labels(vol_dir, cases=None)`, `to_native_resolution(P, G_native, post=None)`, `score_native(P, G_native, post=None)`: scoring on the native 512² label grid (nearest-neighbour upsampling as in TransUNet, on the inverse of the dataset's 224² downsampling). `native_index(native, small)` gives that index map.
- `POST_VARIANTS`, `keep_largest_cc`, `keep_cc_frac`, `selective_lcc`: 3D connected-component post-processing.
- `load_ema_checkpoint(model, path, device)`, `model_kwargs_from_checkpoint(ckpt)`, `summary_row(res, **labels)`, `per_case_frame(res)`, `check_eval_loader(loader)`.

### [`asympt/utils/augmentation.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/augmentation.py)
- `def elastic_deformation(image, label, alpha=8.0, grid_size=6, p=0.3)`: smooth control-point field, displacement up to `alpha` pixels.
- `def random_scale_crop(image, label, scale_range=(0.8, 1.2), p=0.5)` ([`asympt/utils/augmentation.py:L86-L147`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/augmentation.py#L86-L147)).
- `def cutout(image, label, num_holes=1, hole_size_range=(0.05, 0.15), p=0.3)` ([`asympt/utils/augmentation.py:L150-L190`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/augmentation.py#L150-L190)).
- `def apply_augmentation_pipeline(image, label, ...)` ([`asympt/utils/augmentation.py:L192-L264`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/augmentation.py#L192-L264)).

### [`asympt/utils/ema.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/ema.py)
- `class EMAModel`: EMA of parameters **and BatchNorm buffers** ($\beta = 0.999$), `apply_shadow()`, `restore()`, and checkpoint serialization (`shadow_params`). `ConstantEMA` (`finetune.py`) and `WarmupEMA` (`train_scratch.py`) track the same tensors (`shadow`).

### [`asympt/utils/visualization.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/visualization.py)
- `def visualize_segmentation(...)` ([`asympt/utils/visualization.py:L41-L132`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/visualization.py#L41-L132)): Displays input, prediction, and ground truth.
- `def visualize_attention_maps(...)` ([`asympt/utils/visualization.py:L134-L205`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/visualization.py#L134-L205)): Visualizes CNN local vs. Transformer global activations.
- `def plot_training_curves(...)` ([`asympt/utils/visualization.py:L207-L258`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/visualization.py#L207-L258)): Plots training and validation loss and Dice curves.
- `def visualize_predictions_grid(...)` ([`asympt/utils/visualization.py:L336-L481`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/visualization.py#L336-L481)): Ranks slices by organ diversity and renders 4-column diagnostic panels with pixel-level error maps.

---

## 4. Execution Pipelines

- **[`train.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py):** Main training entry point ([`Trainer`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py#L187-L718)).
- **[`evaluate.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/evaluate.py):** Benchmark evaluation entry point ([`Evaluator`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/evaluate.py#L70-L420)).
- **[`inference.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/inference.py):** Production inference runner ([`Inferencer`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/inference.py#L54-L245)).
- **[`test_model.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/test_model.py):** Automated unit test suite verifying layers, losses, metrics, and gradient flow.
