# AsymPT Documentation Hub

Welcome to the comprehensive technical documentation for **AsymPT** (*Asymmetric Parallel Transformer for Medical Image Segmentation*).

---

## 📚 Documentation Index

| Document | Description | Key Topics |
| :--- | :--- | :--- |
| 🏗️ [**Architecture Specification**](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/docs/ARCHITECTURE.md) | In-depth network design & layer breakdown | Asymmetric Parallelism, EfficientNet-B3 encoder, Parallel Hybrid Block, Gated Fusion, Dual Swin Bottleneck, GCV FiLM Injection, AFNetDecoder, $112\times 112$ skip projection |
| 🩻 [**Dataset & Augmentation Guide**](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/docs/DATASET_AND_AUGMENTATION.md) | Data loading, normalization, and augmentations | Synapse 9-class definitions, HU Z-Score windowing, `CachedSynapseDataset` RAM caching, elastic deformation, random scale-crop, cutout erasing |
| 🎯 [**Losses & Training Guide**](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/docs/LOSSES_AND_TRAINING.md) | Optimization & loss formulation | Dice loss, label-smoothed cross-entropy, focal loss, distance-transform boundary loss, deep supervision, differential LR groups, AdamW, cosine annealing, EMA shadow weights |
| 📊 [**Evaluation & Benchmarks**](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/docs/EVALUATION_AND_BENCHMARKS.md) | Metrics, results, and research standards | Academic single-pass evaluation protocol (**Strict No-TTA Policy**), Dice, HD95, Synapse per-class benchmark table (87.88% Dice), error map decomposition |
| 📖 [**API Reference**](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/docs/API_REFERENCE.md) | Symbol-by-symbol code reference | Classes, methods, functions, tensor shapes, and line references across all packages (`models`, `datasets`, `utils`, `train.py`, `evaluate.py`, `inference.py`) |
| 🛠️ [**Chronological Technical Diary**](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/docs/TECHNICAL_DIARY.md) | Historical engineering journey (Phases 1–6) | Development history, bug fixes, CPU bottleneck elimination, performance milestones from inception to 87.88% SOTA |

---

## ⚡ Quick Navigation

- **Model Architecture Definition:** [`asympt/models/asympt.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/asympt.py)
- **Training Hyperparameter Configuration:** [`configs/config.yaml`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/configs/config.yaml)
- **Training Entry Point:** [`train.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py)
- **Evaluation Entry Point:** [`evaluate.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/evaluate.py)
- **Inference Entry Point:** [`inference.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/inference.py)
- **Unit Testing Suite:** [`test_model.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/test_model.py)
- **Research Rules & Constraints:** [`AGENTS.md`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/AGENTS.md)
