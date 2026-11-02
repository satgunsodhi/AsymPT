# AsymPT: Loss Functions & Training Pipeline

This document details the multi-task composite loss formulations, optimization strategies, differential learning rates, exponential moving average, and training loop mechanics in **AsymPT**.

---

## 1. Multi-Task Composite Loss Objectives: [`asympt/utils/losses.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py)

Medical image segmentation on abdominal CT requires addressing severe class imbalance (e.g. large Liver volume vs. small Gallbladder and Aorta) and high inter-patient boundary variability. AsymPT uses a combined loss objective integrating four complementary loss terms.

```
                      Predictions (Logits) & Ground Truth
                                       │
        ┌───────────────────┬──────────┴─────────┬───────────────────┐
        │                   │                    │                   │
        ▼                   ▼                    ▼                   ▼
┌───────────────┐   ┌───────────────┐    ┌───────────────┐   ┌───────────────┐
│   Dice Loss   │   │  CE Loss with │    │   Focal Loss  │   │ Boundary Loss │
│  (Overlap)    │   │Label Smoothing│    │(Hard Negatives│   │  (Contour DT) │
└───────┬───────┘   └───────┬───────┘    └───────┬───────┘   └───────┬───────┘
        │                   │                    │                   │
   w_dice = 1.5        w_ce = 1.0          w_focal = 0.3      w_boundary = 0.5
        │                   │                    │                   │
        └───────────────────┼────────────────────┴───────────────────┘
                            │
                            ▼
              ┌───────────────────────────┐
              │  Combined Multi-Loss      │
              │  [asympt/utils/losses.py:L261]   │
              └─────────────┬─────────────┘
                            │
                            ▼
              ┌───────────────────────────┐
              │ Deep Supervision Wrapper  │
              │ (1.0·main + 0.4·ds1 +     │
              │  0.2·ds2)                 │
              │ [asympt/utils/losses.py:L355]    │
              └───────────────────────────┘
```

---

### 1.1 Multi-Class Soft Dice Loss: [`DiceLoss`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py#L18-L82)
Calculates continuous spatial overlap between predicted softmax probabilities $p_{i,k}$ and one-hot ground-truth $y_{i,k}$:

$$\mathcal{L}_{\text{Dice}} = 1 - \frac{1}{K}\sum_{k=1}^{K} \frac{2 \sum_{i} p_{i,k} y_{i,k} + \epsilon}{\sum_{i} p_{i,k} + \sum_{i} y_{i,k} + \epsilon}$$

- **Class weights:** with per-class weights $w_k$ the class average becomes the normalised weighted mean $\sum_k w_k\,\text{DSC}_k / \sum_k w_k$, so the loss stays in $[0, 1]$.
- **Smooth Factor:** $\epsilon = 1.0$ ([`asympt/utils/losses.py:L41`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py#L41)).
- **Weight:** $w_{\text{dice}} = 1.5$ (heavier Dice weighting directly optimizes the evaluation metric).

---

### 1.2 Cross-Entropy Loss with Label Smoothing
Implemented via `nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)` ([`asympt/utils/losses.py:L295-L297`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py#L295-L297)).

$$\mathcal{L}_{\text{CE}} = - \sum_{k=1}^{K} \tilde{y}_{i,k} \log p_{i,k}$$

$$\tilde{y}_{i,k} = (1 - \alpha_{\text{ls}}) y_{i,k} + \frac{\alpha_{\text{ls}}}{K}$$

- **Smoothing Factor:** $\alpha_{\text{ls}} = 0.05$.
- **Function:** Prevents the softmax layer from driving logit activations to infinity on ambiguous organ borders, reducing overconfidence and closing the generalization gap.

---

### 1.3 Focal Loss: [`FocalLoss`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py#L84-L138)
Down-weights well-classified easy background pixels and focuses training on hard negative organ transitions (Lin et al., ICCV 2017):

$$\mathcal{L}_{\text{Focal}} = - \alpha (1 - p_{t})^\gamma \log(p_t)$$

- **Hyperparameters:** Focusing parameter $\gamma = 2.0$, alpha $\alpha = 0.25$, weight $w_{\text{focal}} = 0.3$ ([`asympt/utils/losses.py:L99-L103`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py#L99-L103)).

---

### 1.4 Signed Distance Boundary Loss: [`BoundaryLoss`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py#L140-L259)
Boundary Loss (Kervadec et al., MIDL 2019) penalizes predictions based on their Euclidean distance to the true organ boundary:
1. **Signed Distance Transform $\phi_k(x)$:** For each foreground organ $k$, computes:
   $$\phi_k(x) = \begin{cases} - \mathcal{D}(x, \partial \Omega_k) & \text{if } x \in \Omega_k \\ + \mathcal{D}(x, \partial \Omega_k) & \text{if } x \notin \Omega_k \end{cases}$$
   where $\partial \Omega_k$ is the contour boundary. Normalized to $[-1, 1]$ ([`asympt/utils/losses.py:L171-L218`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py#L171-L218)).
2. **Loss Formulation:**
   $$\mathcal{L}_{\text{Boundary}} = \frac{1}{K-1} \sum_{k=1}^{K-1} \int_{\Omega} p_k(x) \phi_k(x) \, dx$$
3. **Linear Warmup Scheduling ([`compute_boundary_warmup_scale`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py#L421-L439)):**
   $$s(t) = \begin{cases} 0.0 & t < 10 \\ \frac{t - 10}{60 - 10} & 10 \le t \le 60 \\ 1.0 & t > 60 \end{cases}$$

---

### 1.5 Deep Supervision Loss: [`DeepSupervisionLoss`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py#L355-L419)
Forces intermediate decoder representations at $28\times 28$ (`ds1`) and $56\times 56$ (`ds2`) to form semantically meaningful segmentations:

$$\mathcal{L}_{\text{total}} = 1.0 \cdot \mathcal{L}_{\text{base}}(\hat{\mathbf{Y}}_{\text{seg}}, \mathbf{Y}) + 0.4 \cdot \mathcal{L}_{\text{base}}(\hat{\mathbf{Y}}_{\text{ds1}}, \mathbf{Y}) + 0.2 \cdot \mathcal{L}_{\text{base}}(\hat{\mathbf{Y}}_{\text{ds2}}, \mathbf{Y})$$

([`asympt/utils/losses.py:L370`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/losses.py#L370), [`train.py:L398`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py#L398)).

---

## 2. Training Engine & Optimization: [`train.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py)

### 2.1 Differential Learning Rate Parameter Groups
Configured via [`AsymPT.get_parameter_groups`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/asympt.py#L291-L305) and [`train.py:L335-L343`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py#L335-L343):

```python
encoder_params = list(self.encoder.parameters())
other_params = [p for p in self.parameters() if id(p) not in encoder_param_ids]

param_groups = [
    {'params': encoder_params, 'lr': base_lr * encoder_lr_scale},  # 3e-4 * 0.1 = 3e-5
    {'params': other_params,   'lr': base_lr}                       # 3e-4
]
```

### 2.2 Optimizer & Sequential Learning Rate Scheduler
- **Optimizer:** `torch.optim.AdamW(param_groups, weight_decay=1e-4)` ([`train.py:L340-L343`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py#L340-L343)).
- **Warmup Schedule:** `LinearLR(start_factor=0.01, end_factor=1.0, total_iters=15)` linearly scales learning rate over the first 15 epochs ([`train.py:L364-L369`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py#L364-L369)).
- **Cosine Annealing:** `CosineAnnealingLR(T_max=epochs-15, eta_min=1e-5)` smoothly decreases learning rate to floor $\eta_{\text{min}} = 1\times 10^{-5}$ ([`train.py:L350-L355`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py#L350-L355)).
- **Combined via SequentialLR:** [`train.py:L371-L375`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py#L371-L375).

### 2.3 Square-Root Inverse Frequency Class Weighting
Implemented in [`train.py:L403-L438`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py#L403-L438):
1. Aggregates pixel counts across all 2,211 training slices.
2. Computes class frequency $f_c = \frac{N_c}{N_{\text{total}}}$.
3. Calculates square-root inverse frequency:
   $$w_c = \sqrt{\frac{1}{f_c \cdot K + 10^{-6}}}, \quad w_c \leftarrow \frac{w_c}{\bar{w}}$$
4. Clamps weights to $[0.7, 2.0]$ to protect large organs while boosting small organs.

### 2.4 Exponential Moving Average (EMA): [`asympt/utils/ema.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/ema.py)
[`EMAModel`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/utils/ema.py#L28-L116) maintains shadow copies of the parameters **and the BatchNorm buffers** (running mean / variance averaged the same way; `num_batches_tracked` copied) with decay rate $\beta = 0.999$, so EMA weights are evaluated with matching normalisation statistics:
$$\theta_{\text{EMA}}^{(t)} = \beta \theta_{\text{EMA}}^{(t-1)} + (1 - \beta) \theta_{\text{model}}^{(t)}$$

- **Step Update:** Called after every optimizer step that actually ran (steps the AMP grad scaler skips on inf/NaN gradients are not averaged in) ([`train.py:L572`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py#L572)).
- **Evaluation Swap:** `ema.apply_shadow()` swaps EMA weights into the network prior to validation ([`train.py:L596`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py#L596)).
- **Training Restore:** `ema.restore()` restores active gradient weights post-validation ([`train.py:L640`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py#L640)).
- **Checkpointing:** Shadow weights are saved directly inside `best_model.pth` ([`train.py:L465-L474`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py#L465-L474)).

### 2.5 Mixed Precision (AMP) & Gradient Clipping
- **Mixed Precision:** Uses `torch.cuda.amp.autocast()` and `GradScaler()` for float16 acceleration ([`train.py:L378`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py#L378), [`L536-L545`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py#L536-L545)).
- **Gradient Clipping:** `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` ([`train.py:L553-L556`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/train.py#L553-L556)).
