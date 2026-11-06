# AsymPT Documentation Hub

Welcome to the comprehensive technical documentation for **AsymPT** (*Asymmetric Parallel Transformer for Medical Image Segmentation*).

---

## 📚 Documentation Index

| Document | Description | Key Topics |
| :--- | :--- | :--- |
| 🏗️ [**Architecture Specification**](../docs/ARCHITECTURE.md) | In-depth network design & layer breakdown | Asymmetric Parallelism, EfficientNet-B3 encoder, Parallel Hybrid Block, Gated Fusion, Dual Swin Bottleneck, GCV FiLM Injection, AFNetDecoder, $112\times 112$ skip projection |
| 🩻 [**Dataset & Augmentation Guide**](../docs/DATASET_AND_AUGMENTATION.md) | Data loading, normalization, and augmentations | Synapse 9-class definitions, HU Z-Score windowing, `CachedSynapseDataset` RAM caching, elastic deformation, random scale-crop, cutout erasing |
| 🎯 [**Losses & Training Guide**](../docs/LOSSES_AND_TRAINING.md) | Optimization & loss formulation | Dice loss, label-smoothed cross-entropy, focal loss, distance-transform boundary loss, deep supervision, differential LR groups, AdamW, cosine annealing, EMA shadow weights |
| 📊 [**Evaluation & Benchmarks**](../docs/EVALUATION_AND_BENCHMARKS.md) | Metrics, results, and research standards | Academic single-pass evaluation protocol (**Strict No-TTA Policy**), Dice, HD95, final results (v4 headline: 82.31 native Dice; 336² row: 83.62) with earlier runs and the superseded slice-pooled figures, error map decomposition |
| 📖 [**API Reference**](../docs/API_REFERENCE.md) | Symbol-by-symbol code reference | Classes, methods, functions, tensor shapes, and line references across all packages (`models`, `datasets`, `utils`, `train.py`, `evaluate.py`, `inference.py`) |
| 🛠️ [**Chronological Technical Diary**](../docs/TECHNICAL_DIARY.md) | Historical engineering journey (Phases 1–10) | Development history, bug fixes, CPU bottleneck elimination, the slice-pooled scoring bug behind the early 87.88% figure and its correction |

---

## ⚡ Quick Navigation

- **Model Architecture Definition:** [`asympt/models/asympt.py`](../asympt/models/asympt.py)
- **Training Hyperparameter Configuration:** [`configs/config.yaml`](../configs/config.yaml)
- **Training Entry Point:** [`train.py`](../train.py)
- **Evaluation Entry Point:** [`evaluate.py`](../evaluate.py)
- **Inference Entry Point:** [`inference.py`](../inference.py)
- **Unit Testing Suite:** [`test_model.py`](../test_model.py)
- **Evaluation rules (no TTA):** [`EVALUATION_AND_BENCHMARKS.md` §1](EVALUATION_AND_BENCHMARKS.md#1--strict-academic-research-rule-zero-test-time-augmentation-tta)
