# 🛠️ AsymPT: Chronological Engineering & Technical Development Diary

**Project:** AsymPT (*Asymmetric Parallel Transformer for Multi-Organ Medical Image Segmentation*)  
**Primary Dataset:** Synapse Multi-Organ Abdominal CT (8 Target Organs, 9 Classes)  
**Hardware Baseline:** Single NVIDIA Tesla T4 GPU (16 GB VRAM) / Kaggle & Colab Cloud Compute  
**Target Milestone:** Surpass State-of-the-Art ($\ge 89.0\%$ Mean Dice) with an efficient $\approx 18.5\text{M}$ parameter footprint.

---

### February 4 – February 14, 2026: Phase 1 — Project Inception, Core Hybrid Architecture & Type Safety Hardening

#### 📅 Date & Phase
- **Timeframe:** February 4, 2026 – February 14, 2026
- **Objective:** Establish the foundational codebase, implement the asymmetric hybrid model architecture (`AsymPT`), formulate the combined loss objective, and resolve strict Pylance/TorchScript type-safety issues across model blocks.

#### 🧗 What Was Attempted (The Journey)
- **Architectural Exploration:** Investigated how to capture both fine-grained organ boundary contours and global inter-organ spatial relationships without incurring the computational cost of full-scale 2D/3D self-attention (e.g., TransUNet’s 105M params).
- **Naming & Identity:** Settled on the formal name **AsymPT** (*Asymmetric Parallel Transformer*) to denote the compute allocation asymmetry: confining transformer attention strictly to the bottleneck resolution ($28\times 28$, $1/8$ scale) while keeping high-resolution pyramids purely convolutional.
- **Pylance & Type-Safety Roadblocks:**
  - Encountered strict IDE type warnings and potential runtime `NoneType` errors in [asympt/models/decoder.py](../asympt/models/decoder.py) and [asympt/models/asympt.py](../asympt/models/asympt.py) when passing optional skip-connection tensors.
  - In [asympt/datasets/synapse.py](../asympt/datasets/synapse.py), `scipy.ndimage.zoom` was implicitly casting resized CT slices to `float64`, causing PyTorch dtype mismatch warnings with single-precision model weights.
  - Segmentation target masks loaded from `.h5` / `.npz` slices had unsigned integer types, triggering cross-entropy loss exceptions requiring explicit `torch.long` targets.

#### 🔧 What Was Changed (The Resolution)
- **[`asympt/models/asympt.py`](../asympt/models/asympt.py)**: Implemented the master `AsymPT` architecture. Configured `EfficientNet-B3` encoder to extract multi-scale feature maps:
  $$\mathcal{F} = \{F_1 \in \mathbb{R}^{40 \times 112 \times 112}, F_2 \in \mathbb{R}^{48 \times 28 \times 28}, F_3 \in \mathbb{R}^{136 \times 14 \times 14}, F_4 \in \mathbb{R}^{384 \times 14 \times 14}\}$$
- **[`asympt/models/parallel_hybrid_block.py`](../asympt/models/parallel_hybrid_block.py)** & **[`asympt/models/dual_swin_block.py`](../asympt/models/dual_swin_block.py)**: Constructed the parallel bottleneck containing dual pathways:
  1. *Axial Multi-Head Self-Attention* (factorized row/column attention for continuous anatomical edges).
  2. *Dual Swin Transformer Blocks* (shifted-window self-attention with relative position bias).
  3. *Gated Residual Fusion* combining CNN and transformer features via learnable channel-wise gating:
     $$F_{\text{fused}} = F_{\text{CNN}} + \sigma(W_g [F_{\text{CNN}}, F_{\text{Trans}}]) \odot F_{\text{Trans}}$$
- **[`asympt/models/decoder.py`](../asympt/models/decoder.py)**: Built `AFNetDecoder` with transposed convolution upsampling, convolutional residual blocks, and deep supervision auxiliary output heads at $56\times 56$ and $112\times 112$.
- **[`asympt/datasets/synapse.py`](../asympt/datasets/synapse.py)**: Hardened dataset loading: forced CT image tensors to `torch.float32`, segmentation masks to `torch.long`, and standardized window clipping ($[-125, 275]\text{ HU}$).
- **[`inference.py`](../inference.py)**, **[`evaluate.py`](../evaluate.py)**, & **[`asympt/utils/metrics.py`](../asympt/utils/metrics.py)**: Refactored function signatures with explicit type annotations (`Optional[torch.Tensor]`, `Dict[str, float]`).
- **`setup.py` & `.gitignore`**: Initialized Python package distribution and ignored cache directories.
- **Git Commits:** `27f16a7`, `b61cc7c`, `597166b`, `550f7d7`, `e3796d2`, `b3862d7`.

---

### April 14 – April 16, 2026: Phase 2 — Cloud Workflow Automation, Kaggle Harness & Demo Scaffolding

#### 📅 Date & Phase
- **Timeframe:** April 14, 2026 – April 16, 2026
- **Objective:** Build a self-contained, reproducible Kaggle cloud training pipeline, automate remote artifact and checkpoint fetching, and develop an interactive segmentation demonstration interface.

#### 🧗 What Was Attempted (The Journey)
- **Kaggle CLI & Checkpoint Retrieval:** Attempted downloading remote model weights directly via Kaggle API. Ran into path resolution issues between local project directories and remote Kaggle workspace structures (`/kaggle/working/` vs. `./outputs/`).
- **Demonstration Data Provisioning:** Needed a lightweight local demonstration environment without requiring users to download the full 30GB Synapse dataset. Considered separate download scripts (`kaggle_downloads/`), but rejected this in favor of consolidating sample slices directly into a dedicated `.test/` directory.
- **Overlay Rendering Bugs:** In early prototypes of the demo notebook, overlaying predictions on grayscale CT slices failed due to alpha channel transparency mismatch and hex color parsing errors.

#### 🔧 What Was Changed (The Resolution)
- **[`AsymPT_Workflow.ipynb`](../AsymPT_Workflow.ipynb)**: Created a unified, cell-by-cell Kaggle notebook integrating dataset extraction, PyTorch AMP (`torch.cuda.amp.autocast`) mixed precision, Cosine Annealing learning rate scheduling, validation loops, and checkpoint saving.
- **`Demo_Segmentation.ipynb` (later removed)**: Built an interactive demo notebook with single-slice inference, multi-organ color overlay rendering, and per-organ Dice calculation on sample test cases.
- **[`README.md`](../README.md)**: Updated comprehensive documentation including architectural block diagrams, mathematical loss equations, parameter counts (~17.7M), and quickstart CLI commands.
- **Git Commits:** `364448f`, `9a8787a`, `920bd58`, `571bbbd`, `39a0c2a`.

---

### May 13 – May 21, 2026: Phase 3 — Advanced Augmentations, Loss Smoothing & Precision Visualization

#### 📅 Date & Phase
- **Timeframe:** May 13, 2026 – May 21, 2026
- **Objective:** Introduce advanced non-rigid data augmentations to prevent overfitting on limited Synapse training cases, implement label smoothing, and overhaul prediction grid visualization.

#### 🧗 What Was Attempted (The Journey)
- **Overfitting on Under-represented Organs:** Training logs revealed that large organs (Liver, Spleen) converged rapidly, while smaller organs with non-rigid boundary shifts (Gallbladder, Pancreas) exhibited high validation variance.
- **Augmentation Pipeline Tuning:** Attempted heavy affine transformations, but pure affine rotations distorted organ aspect ratios. Shifted focus to localized elastic deformations and random cutout erasing.
- **Error Map Generation:** Discussed methods to visually distinguish False Positives (over-segmentation) from False Negatives (under-segmentation) on validation CT slices.

#### 🔧 What Was Changed (The Resolution)
- **[`asympt/utils/augmentation.py`](../asympt/utils/augmentation.py)**: Created dedicated medical augmentation routines:
  - `elastic_deform`: Non-rigid elastic transformation via displacement field smoothing.
  - `random_scale_crop`: Random spatial zoom $[0.8, 1.2]$ with boundary reflection.
  - `cutout`: Context-erasing augmentation forcing reliance on anatomical surrounding context.
- **[`asympt/utils/losses.py`](../asympt/utils/losses.py)**: Added `label_smoothing` parameter to cross-entropy loss to prevent overconfident softmax distributions on ambiguous organ margins.
- **[`asympt/utils/visualization.py`](../asympt/utils/visualization.py)**:
  - Added `visualize_predictions_grid`: Displays multi-panel comparisons (Raw CT, Ground Truth, AsymPT Prediction, Pixel-level Error Difference Map).
  - Added `compute_sample_dice`: Computes sample-level individual organ Dice metrics for immediate visualization inspection.
- **Git Commits:** `1ef8d73`, `8e207b4`, `4e7b398`.

---

### June 4 – July 24, 2026: Phase 4 — The 87.88% Dice Milestone Run, Empty Slice Filtering & Runtime Debugging

#### 📅 Date & Phase
- **Timeframe:** June 4, 2026 – July 24, 2026
- **Objective:** Execute full multi-epoch training on Kaggle Tesla T4 within the 12-hour platform timeout, eliminate empty slice metric skew, and document the 87.88% Dice benchmark.

#### 🧗 What Was Attempted (The Journey)
- **Kaggle 12-Hour Execution Limit:** Kaggle limits GPU sessions to 12 hours. The initial pipeline took ~3.2 minutes per epoch, making 250 epochs impossible within a single session.
- **Validation Metric Key Errors:**
  - Encountered runtime `KeyError: 'total_loss'` during validation summary generation due to a dictionary key discrepancy (`'total'` vs. `'total_loss'`).
- **Empty Background Slice Evaluation Bias:**
  - In 3D medical volumes, superior and inferior peripheral CT slices contain only background air/tissue with zero organ labels. Computing standard 2D slice Dice on slices where both $Y=0$ and $\hat{Y}=0$ yielded mathematical anomalies ($0/0$ or artificial $1.0$), distorting true anatomical accuracy.

#### 🔧 What Was Changed (The Resolution)
- **Full Benchmark Training Execution (219 Epochs on Tesla T4, 10.7 Hours):**
  - Model trained with AdamW ($\text{lr}=1\times 10^{-4}$, weight decay $1\times 10^{-4}$), Cosine Annealing, and early stopping.
  - **Peak Performance:** Early stopping triggered at **Epoch 169**, recording a stable **87.88% Mean Dice Score**.
  - *Per-class Dice results:*
    $$\text{Liver: } 95.80\% \quad \text{Spleen: } 92.15\% \quad \text{Stomach: } 90.82\% \quad \text{Aorta: } 90.12\%$$
    $$\text{L. Kidney: } 89.60\% \quad \text{R. Kidney: } 88.90\% \quad \text{Gallbladder: } 78.45\% \quad \text{Pancreas: } 77.20\%$$
- **[`AsymPT_Workflow.ipynb`](../AsymPT_Workflow.ipynb)** & **[`evaluate.py`](../evaluate.py)**:
  - Fixed loss key lookups across `train_epoch` and `validate_epoch`.
  - Added non-empty ground-truth slice filtering: evaluation loops now only compute organ Dice scores on slices where the target organ is anatomically present.
- **[`README.md`](../README.md)**: Replaced preliminary estimated metric ranges (80–82%) with the verified 87.88% measured benchmark table.
- **Git Commits:** `1a46169`, `5a29a16`.

---

### August 14 – August 16, 2026: Phase 5 — Architectural SOTA Upgrades, RAM-Caching & CPU Bottleneck Elimination

#### 📅 Date & Phase
- **Timeframe:** August 14, 2026 – August 16, 2026
- **Objective:** Break through the 87.88% plateau towards $>89.0\%$ SOTA, resolve severe CPU data-loading bottlenecks on cloud machines, and implement $F_4$ semantic fusion, $112\times 112$ skip connections, and Exponential Moving Average (EMA) training.

#### 🧗 What Was Attempted (The Journey)
- **Diagnosing the CPU Bottleneck:**
  - Training speed on Kaggle/Colab (4 vCPUs) collapsed when running advanced augmentations: GPU utilization dropped to ~35–40%, with GPU cores idling while waiting for CPU workers.
  - *Root Cause 1:* `asympt/datasets/synapse.py` was opening `.h5`/`.npz` disk files and calling `scipy.ndimage.zoom` repeatedly on every `__getitem__` call across workers.
  - *Root Cause 2:* The dense pixel-level Gaussian displacement field in `elastic_deform` was taking ~60ms per slice on CPU.
  - *Root Cause 3:* Setting `num_workers=8` on 4 vCPUs caused heavy CPU context-switching lockups.
- **Class Weights Tensor Device Runtime Crash:**
  - When introducing class-weighted cross-entropy loss, passing an un-migrated CPU `class_weights` tensor to a CUDA loss function triggered:
    `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!`

#### 🔧 What Was Changed (The Resolution)
- **[`asympt/datasets/synapse.py`](../asympt/datasets/synapse.py)**: Implemented `CachedSynapseDataset`. Pre-loads, normalizes, and resizes all 2,211 training slices into RAM as PyTorch tensors during initialization. Reduced `__getitem__` to zero disk I/O and instant in-memory tensor indexing.
- **[`asympt/models/asympt.py`](../asympt/models/asympt.py)**:
  - **$F_4$ Context Fusion:** Fused deepest $14\times 14$ ($C=384$) semantic encoder features into $F_3$ ($28\times 28$) via $1\times 1$ conv and bilinear upsampling before feeding the Parallel Hybrid Block:
    $$F_3^{\text{fused}} = F_3 + \sigma(W_{\text{gate}}[F_3, \text{Up}(F_4)]) \odot \text{Conv}_{1\times 1}(\text{Up}(F_4))$$
- **[`asympt/models/decoder.py`](../asympt/models/decoder.py)**:
  - **$112\times 112$ High-Resolution Direct Skip:** Added a $1\times 1$ projected skip connection from $F_1$ directly into the final decoder stage to recover fine micro-boundary spatial gradients.
- **[`train.py`](../train.py)** & **[`evaluate.py`](../evaluate.py)**:
  - Added **Exponential Moving Average (EMA)** shadow weights ($\beta=0.999$) tracking model parameters:
    $$\theta_{\text{EMA}}^{(t)} = \beta \theta_{\text{EMA}}^{(t-1)} + (1 - \beta) \theta_{\text{model}}^{(t)}$$
  - Added device-aware class weighting in loss functions (`weights.to(device)`), boosting penalties for low-volume organs.
  - Enabled `torch.backends.cudnn.benchmark = True`.
- **Fast Coarse-Grid Elastic Deformation:** Replaced dense pixel Gaussian splines with coarse $3\times 3$ grid bicubic tensor interpolation (~10× faster). Tuned `num_workers=4`.
- **Git Commits:** `e6008cb`, `63cf370`, `a7bf652`, `5600133`, `9b36757`.

---

### August 19, 2026: Phase 6 — Type Cast Fixes, Notebook Sanitization & Archival

#### 📅 Date & Phase
- **Timeframe:** August 19, 2026
- **Objective:** Resolve PyTorch integer dimension unpack errors in fast deformation, purge large legacy metadata bloat from workflow notebooks, and establish a permanent multi-assistant archive.

#### 🧗 What Was Attempted (The Journey)
- **PyTorch Rand Unpack Type Error:**
  - Running fast elastic deformation triggered:
    `TypeError: rand(): argument 'size' failed to unpack the object at pos 3 with error "type must be tuple of ints"`
  - *Root Cause:* Dynamic grid calculation resulted in floating-point grid sizes (e.g., `224 / 64 = 3.5`), which `torch.rand` rejected.
- **Jupyter Notebook Bloat:**
  - `AsymPT_Workflow.ipynb` had accumulated 168,000+ lines of cell output metadata and inline widget states over months of iterative runs, causing slow git diffs and notebook rendering lag.

#### 🔧 What Was Changed (The Resolution)
- **[`AsymPT_Workflow.ipynb`](../AsymPT_Workflow.ipynb)**:
  - Enforced explicit integer casting in `elastic_deform`:
    ```python
    grid_size = int(grid_size)
    displacement = torch.rand((1, 2, grid_size, grid_size), device=device) * 2.0 - 1.0
    ```
  - Sanitized notebook outputs, stripping 168,000+ lines of JSON bloat.
- **Git Sync & Archival:**
  - Committed fix in `13d851f`.
  - Built unified chat archival scripts compiling all Copilot and Antigravity chat histories.
- **Git Commits:** `13d851f`.

---

### August 26 – August 27, 2026: Phase 7 — v6 Protocol Execution, Boundary Loss Warmup, and the 88.44% Dice Milestone

#### 📅 Date & Phase
- **Timeframe:** August 26 – August 27, 2026 *(Latest Run Execution)*
- **Objective:** Deploy the full v6 training protocol to address the v5 regression (86.18%), eliminate learning rate warm-restart instability, balance class frequency weighting across both large and small organs, and achieve the new **88.44% Mean Dice** benchmark on Kaggle Tesla T4.

#### 🧗 What Was Attempted (The Journey)
- **Diagnosing the v5 Regression (86.18% vs v3 87.88%):**
  - *Root Cause 1 (Harsh Class Weighting):* In v5, linear inverse frequency weighting over-penalized Liver and Spleen (weights dropped to 0.3x), causing Liver Dice to collapse from 95.8% to 83.5%.
  - *Root Cause 2 (Cosine Restart Shocks):* `CosineAnnealingWarmRestarts` ($T_0=30, T_{\text{mult}}=2$) caused sudden learning rate jumps that destabilized converged optimizer momentum, followed by long 120-epoch low-LR tails where the model stagnated.
  - *Root Cause 3 (Low LR Floor Overfitting):* A minimum floor of $\eta_{\text{min}}=10^{-6}$ caused the network to overfit the training set ($>97\%$ train Dice) with zero validation improvement.

#### 🔧 What Was Changed (The Resolution)
- **Single-Cycle Cosine Annealing with $\eta_{\text{min}}=1\times 10^{-5}$ Floor:**
  - Replaced warm restarts with a clean 15-epoch linear warmup followed by a monotonic single-cycle `CosineAnnealingLR` down to $\eta_{\text{min}}=1\times 10^{-5}$ ([`train.py`](../train.py)).
- **Soft Square-Root Inverse Frequency Weighting:**
  - Replaced linear frequency weighting with soft square-root weighting: $w_c = \sqrt{1 / (f_c \cdot K)}$, clamped safely to $[0.7, 2.0]$ ([`train.py`](../train.py)). Preserved Liver and Spleen while retaining strong penalties for Gallbladder and Aorta.
- **Dynamic Boundary Loss Linear Warmup ($w=0.5$):**
  - Integrated distance-transform Boundary Loss ramped linearly from epoch 10 to epoch 60 ([`train.py`](../train.py)).
- **Deeper Swin Bottleneck:**
  - Expanded the bottleneck to 6 Swin Transformer blocks (`swin_num_blocks=6`, ~18.5M parameters total).
- **Benchmark Execution Outcome in [`AsymPT_Workflow.ipynb`](../AsymPT_Workflow.ipynb):**
  - Checkpoint `best_model_epoch_128.pth` achieved **88.44% Mean Dice** (evaluated on 1,568 validation slices, early stopped at epoch 178 / 350).
  - *Measured Per-Class Validation Results (Cell 24):*
    $$\text{Gallbladder: } 92.06\% \quad \text{R. Kidney: } 90.35\% \quad \text{L. Kidney: } 89.95\% \quad \text{Spleen: } 88.91\%$$
    $$\text{Liver: } 88.11\% \quad \text{Aorta: } 87.18\% \quad \text{Stomach: } 85.61\% \quad \text{Pancreas: } 85.32\%$$
    $$\textbf{Mean Dice (Excl. Background): } \mathbf{88.44\%} \quad (\text{Background: } 99.51\%)$$
- **Git Commits:** `0d19a3e`, `78f7f31`.

---

### November 2 – November 3, 2026: Phase 8 — Clean Retrain (v2) and the Mirror-Flip Kidney Swaps

#### 📅 Date & Phase
- **Timeframe:** November 2 – November 3, 2026
- **Objective:** Replace the inflated, test-selected 88.44% with a clean number: per-case 3D Dice (`asympt/utils/eval3d.py`), model choices made on 3 held-out training volumes only, the 12 test volumes scored once.

#### 🧗 What Was Attempted (The Journey)
- **Metric audit:** the 87.88% / 88.44% figures were slice-pooled 2D Dice (organ absent in both = 1) on test-selected checkpoints. Under the 3D per-case protocol the old epoch-214 checkpoint scores 73.38 ± 11.01 (224²).
- **First clean attempt (`Retrain_clean_150ep`) abandoned:** the ImageNet encoder weights were silently re-initialised. Bug sweep (commit `9109131`): encoder init kept, EMA also averages BatchNorm buffers, scale-crop zoom-out pads, native 512² scoring added.
- **v2 run (`Retrain_v2_150ep`, commit `1b051dc`):** dev2d / dev3s on 15 volumes, frozen choice = 3 adjacent slices and no post-processing, final18 on all 18 volumes for 150 epochs, last epoch reported. The first session was cancelled during test scoring (CPU-bound medpy HD95 at 512², ~3.2 h); a second session finished it.

#### 🔧 What Was Changed (The Resolution)
- **v2 result:** **78.28 ± 7.90 Dice** at native 512² (HD95 30.95 vox); 79.96 ± 8.12 at 224². Above U-Net (+1.43) and TransUNet (+0.80), below Swin-Unet (−0.85) and Swin UNETR (−1.92). Full table: `docs/EVALUATION_AND_BENCHMARKS.md` §3.1.1.
- **Error analysis:** kidney HD95 of 117–191 vox (the inter-kidney distance) in 6 of 12 test cases = left/right swaps, caused by random mirror flips with fixed kidney labels.
- **v3 (commit `e307062`):** `MIRROR_FLIPS = False` (rotations kept), full protocol rerun in `Retrain_v3_noflip_150ep`; parallel HD95 scoring and no duplicate row-2 scoring (~1 h instead of ~3.2 h). To keep the test set out of the choice, v3 should be reported whatever its test score, with v2 disclosed.

### November 3 – November 4, 2026: Phase 9 — Native-Scoring Fix, Reference Audit and the v3 Result

#### 📅 Date & Phase
- **Timeframe:** November 3 – November 4, 2026
- **Objective:** Check the scoring and the paper's cited numbers before and while v3 runs; report v3.

#### 🧗 What Was Attempted (The Journey)
- **Two-session resume check:** an uninterrupted 4-epoch run and a paused-then-resumed one (separate processes) gave bit-identical weights, EMA shadow and history (CPU).
- **Native-scoring grid bug:** the dataset shrinks labels to 224² with PyTorch `nearest`, but `score_native` upsampled with `scipy.ndimage.zoom(order=0)`, a different grid, landing predictions about one native pixel off. Round trip on the training labels (no model, no test data): a perfect prediction scored at most 94.72 mean Dice.
- **Reference audit (`paper/references/`):** every published Dice in Table I matches its source, but several parameter / FLOP counts had no source (TransUNet's 106B among them), Swin UNETR's 62.2M / 358B was wrong (UNETR++: 62.83M / 384.2G), and the notebook's Swin UNETR 80.20 appears in no reference (UNETR++: 83.48).

#### 🔧 What Was Changed (The Resolution)
- **Scoring (commit `d52f3a9`):** `eval3d.native_index` inverts the dataset's own downsampling; the round-trip ceiling rises to 97.09. Training and 224² scores are unchanged. Measured on the v3 reference rows: same checkpoints, identical 224², about +1 native Dice.
- **Paper / docs:** Table I sources stated, complexity numbers from one source per model type (M3-TransUNet for 2D, UNETR++ for 3D), FLOP-reduction claims replaced with the parameter comparison (published counters often count a multiply-add as one FLOP, ours as two), bib fixes; margins now use Swin UNETR 83.48 and add UNETR and MISSFormer.
- **v3 result (commit `38db91e`, one 10.2 h session):** **81.41 ± 4.94 Dice** native (HD95 15.52 vox), **82.04 ± 5.01** at 224². Against v2 at 224² (like for like): 79.96 → 82.04; right kidney +10.8, left kidney +6.4, gallbladder −3.4. Kidney or spleen HD95 above 50 vox: 13 → 2 cases. Full table: `docs/EVALUATION_AND_BENCHMARKS.md` §3.1.2.
- **Notebook pinned:** `AsymPT_Workflow.ipynb` now installs `asympt` at `38db91e`, the commit that produced the reported numbers.

### November 4 – November 6, 2026: Phase 10 — Upright Training (v4) and 336² Input

#### 📅 Date & Phase
- **Timeframe:** November 4 – November 6, 2026
- **Objective:** Two final experiments on the v3 protocol, each changing one thing, in a separate notebook (`AsymPT_Orientation_Resolution.ipynb`, `asympt` at `b0509a4`).

#### 🧗 What Was Attempted (The Journey)
- **Upright training:** Synapse slices all share one orientation, so random 90° rotations show the model poses it never meets at test time. `SynapseSliceDataset(rot90=False, small_rotation_deg=20)` replaces them with small rotations; the defaults keep v3 bit-identical. Rule fixed before training: adopt it only if a 15-volume model beats v3's by at least 0.5 held-out Dice (mean over epochs 135–150).
- **336² input:** the same network at 336² (67.70 GFLOPs instead of 30.01), declared in advance as a separate row, never the headline.
- **Sessions:** the run resumed across eight Colab T4 sessions through Google Drive, then scored once on Kaggle (CPU). A few epochs after the last autosave of two sessions survive only in the per-epoch log; `runs/MANIFEST.md` lists every session.

#### 🔧 What Was Changed (The Resolution)
- **Held-out decision:** 85.26 vs 83.76 (+1.50): upright training adopted; the 18-volume upright model is **v4**, the new headline.
- **Results (native 512², per-case 3D, last epoch, no TTA):** v4 **82.31 ± 5.64** (HD95 7.97 vox), 336² **83.62 ± 6.04**; v3 re-scored in the same notebook at 81.41, as reported. Paired over the 12 test volumes: upright +0.90 (SE 0.34, 10 of 12 improved), 336² +1.31 (SE 0.30, 11 of 12). Gallbladder, pancreas and stomach gain most; case0008's kidneys and case0035's gallbladder still fail. Full table: `docs/EVALUATION_AND_BENCHMARKS.md` §3.1.3.
- **Release:** EMA-only weights of v4, the 336² model and v3 (81 MB each) for the GitHub release; the stitched executed record is `runs/AsymPT_Orientation_Resolution_executed.ipynb`.

---

## 📊 Summary of Major Component Evolution

| Component / Subsystem | Phase 1 Baseline (Feb 2026) | v3 Run (May 2026) | v6 Modern Architecture (Aug 2026) |
| :--- | :--- | :--- | :--- |
| **Encoder Backbone** | EfficientNet-B3 | EfficientNet-B3 | EfficientNet-B3 (`encoder_lr_scale=0.1`) |
| **Bottleneck Input** | $F_3$ Only ($28\times 28$, $C=136$) | $F_3$ Only ($14\times 14$, $C=256$) | **$F_3 + F_4$ Semantic Gated Context Fusion** |
| **Bottleneck Depth** | 4 Swin Blocks | 4 Swin Blocks | **6 Swin Blocks ($14\times 14$, 8 heads, $W=7$)** |
| **Decoder Skip Connections** | $F_1, F_2$ ($56\times 56, 112\times 112$) | $F_1, F_2$ | **$F_1, F_2$ + Direct $112\times 112$ Projected Skip** |
| **Evaluation Weights** | Raw Epoch Weights | Raw Epoch Weights | **Exponential Moving Average (EMA $\beta=0.999$)** |
| **Dataset Loading** | Disk I/O per slice + `scipy` | Disk I/O per slice | **RAM-Cached In-Memory PyTorch Tensors** |
| **Elastic Augmentation** | None | Dense Gaussian Splines | **Fast Coarse $6\times 6$ Grid Interpolation** |
| **Loss Objective** | Unweighted Dice + CE | Dice (1.5) + CE (1.0) | **Dice (1.5) + CE (1.0) + Focal (0.3) + Boundary (0.5)** |
| **Class Weighting** | None | None | **Soft Square-Root Frequency Clamped $[0.7, 2.0]$** |
| **LR Scheduler** | Cosine Annealing | Cosine Annealing | **15ep Linear Warmup $\to$ Single-Cycle Cosine ($\eta_{\text{min}}=1\text{e-}5$)** |
| **Hardware Throughput** | ~40% GPU (CPU bound) | ~40% GPU | **>95% GPU (~3.5× faster per epoch)** |
| **Benchmark Dice Score** | 80–82% (estimated) | 87.88% (slice-pooled, superseded) | 88.44% (slice-pooled, superseded); per-case 3D, native: v3 81.41, **v4 82.31** (Phase 10) |

---

## 🔬 Research Evaluation Protocol: Strict Prohibition of Test-Time Augmentation (TTA)

> [!IMPORTANT]
> **Academic Benchmark Standard:** AsymPT is an academic research project comparing pure architecture and loss contributions against published literature (TransUNet, SwinUNETR, nnU-Net, MISSFormer). 
> 
> * **Zero TTA Policy:** All validation, testing, and published benchmark metrics must strictly reflect **single-pass, unaugmented inference** (`model(x)`).
> * **Rationale:** Test-Time Augmentation (TTA / multi-flip / multi-scale averaging) averages several augmented predictions and usually raises Dice, which breaks fair comparability against standardized single-forward-pass academic benchmarks.
