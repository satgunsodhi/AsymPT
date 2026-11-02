# AsymPT: Architectural Specification

This document provides an in-depth technical breakdown of the **AsymPT** (*Asymmetric Parallel Transformer*) architecture for multi-organ medical image segmentation.

---

## 1. Architectural Philosophy: Asymmetric Parallelism

Standard vision transformers apply self-attention globally or uniformly across all feature scales. In high-resolution medical CT volumes ($224 \times 224$), this induces quadratic computational complexity ($\mathcal{O}(N^2)$) and heavy memory consumption.

**AsymPT** resolves this through **Asymmetric Parallelism**:
- **High Resolutions ($224\times 224 \to 56\times 56$):** Pure CNN feature extraction via an ImageNet-pretrained [EfficientNet-B3](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/encoder.py#L21-L109) backbone.
- **Intermediate Resolution ($28\times 28$):** A [Parallel Hybrid Block](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/parallel_hybrid_block.py#L229-L318) executing parallel CNN and Swin Transformer pathways with adaptive channel-wise [Gated Fusion](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/parallel_hybrid_block.py#L172-L227).
- **Bottleneck Resolution ($14\times 14$):** A pure [Dual-Swin Transformer Block](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/dual_swin_block.py#L17-L140) (6 blocks in v6) for global context modeling ($HW=196$ tokens) with a [Global Context Vector (GCV)](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/dual_swin_block.py#L88-L94).
- **Decoder:** An attention-gated multi-scale U-Net decoder ([`AFNetDecoder`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/decoder.py#L227-L392)) with direct high-resolution skips ($112\times 112$) and Deep Supervision auxiliary heads.

---

## 2. End-to-End Tensor Flow Diagram

```
                        ┌─────────────────────────────────────────┐
                        │          Input Image (224×224)          │
                        │             [B, 3, 224, 224]            │
                        └────────────────────┬────────────────────┘
                                             │
                      ┌──────────────────────▼──────────────────────┐
                      │  EfficientNet-B3 Multi-Scale CNN Encoder    │
                      │  [asympt/models/encoder.py:L21-L109]               │
                      └──────┬──────────┬──────────┬──────────┬─────┘
                             │          │          │          │
                       F1 (56×56)  F2 (28×28)  F3 (14×14)  F4 (7×7)
                       (32 ch)     (48 ch)     (136 ch)    (384 ch)
                             │          │          │          │
                     ┌───────▼───┐┌─────▼─────┐┌───▼───────┐┌─▼─────────┐
                     │  Proj F1  ││  Proj F2  ││  Proj F3  ││  Proj F4  │
                     │  (64 ch)  ││  (128 ch) ││  (256 ch) ││  (256 ch) │
                     └───────┬───┘└─────┬─────┘└───┬───────┘└─┬─────────┘
                             │          │          │          │
                             │          │          │   ┌──────▼──────┐
                             │          │          │   │  Upsample   │
                             │          │          │   │  (14×14)    │
                             │          │          │   └──────┬──────┘
                             │          │          │          │
                             │          │      ┌───▼──────────▼────┐
                             │          │      │ Gated Context     │
                             │          │      │ Fusion (F3 + F4)  │
                             │          │      │ [asympt.py:L246]  │
                             │          │      └───┬───────────────┘
                             │          │          │
                             │     ┌────▼────┐ ┌───▼─────────────┐
                             │     │ Parallel│ │ Dual Swin       │
                             │     │ Hybrid  │ │ Transformer     │
                             │     │ (28×28) │ │ Bottleneck (6b) │
                             │     └────┬────┘ └───┬─────────────┘
                             │          │          │
                             │          │          ├──────────────────────┐
                             │          │          │                      │
                             │          │          │ Bottleneck Feat      │ GCV Vector
                             │          │          │ [B, 256, 14, 14]     │ [B, 256]
                             │          │          │                      │
           ┌─────────────────┼──────────┼──────────┼──────────────┐       │
           │                 │          │          │              │       │
   ┌───────▼───────┐         │          │     ┌────▼────────┐     │       │
   │ Bilinear Up   │         │          │     │ GCV Injector│◄────┼───────┘
   │ 56×56→112×112 │         │          │     │ (FiLM Scale)│     │
   └───────┬───────┘         │          │     └────┬────────┘     │
           │ (32 ch)         │          │          │ (256 ch)     │
           │                 │          │     ┌────▼────────┐     │
           │                 │          └────►│  Decoder 0  │     │ (14×14 → 28×28)
           │                 │                └────┬────────┘     │
           │                 │ (64 ch)             │ (256 ch)     │
           │                 └───────────────►┌────▼────────┐     │
           │                                  │  Decoder 1  │     │ (28×28 → 56×56)
           │ (32 ch)                          └────┬────────┘     │
           └─────────────────────────────────►┌────▼────────┐     │
                                              │  Decoder 2  │     │ (56×56 → 112×112)
                                              └────┬────────┘     │
                                                   │ (64 ch)      │
                                              ┌────▼────────┐     │
                                              │  Decoder 3  │     │ (112×112 → 224×224)
                                              └────┬────────┘     │
                                                   │ (32 ch)      │
                                              ┌────▼────────┐     │
                                              │  Seg Head   │     │
                                              └────┬────────┘     │
                                                   │              │
                                        ┌──────────▼──────────┐   │
                                        │ Final Prediction    │   │
                                        │ [B, 9, 224, 224]    │   │
                                        └─────────────────────┘   │
                                                                  │
                                     U-Net Multi-Resolution Decoder
```

---

## 3. Detailed Component Specifications

### 3.1 Feature Extraction: [`EfficientNetEncoder`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/encoder.py#L21-L109)
- **Source:** [`asympt/models/encoder.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/encoder.py)
- **Backbone:** `timm.create_model('efficientnet_b3', pretrained=True, features_only=True, out_indices=(1, 2, 3, 4))` ([`asympt/models/encoder.py:L50-L55`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/encoder.py#L50-L55)).
- **Extracted Tensors:**
  - $F_1 \in \mathbb{R}^{B \times 32 \times 56 \times 56}$
  - $F_2 \in \mathbb{R}^{B \times 48 \times 28 \times 28}$
  - $F_3 \in \mathbb{R}^{B \times 136 \times 14 \times 14}$
  - $F_4 \in \mathbb{R}^{B \times 384 \times 7 \times 7}$
- **Projection Layers:** Standardizes feature channels using $1\times 1$ Conv $\to$ BatchNorm $\to$ SiLU ([`asympt/models/asympt.py:L116-L139`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/asympt.py#L116-L139)).

### 3.2 $F_4 \to F_3$ Gated Context Fusion
- **Source:** [`asympt/models/asympt.py:L143-L153`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/asympt.py#L143-L153), [`asympt/models/asympt.py:L246-L256`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/asympt.py#L246-L256)
- **Operation:** Deepest semantic context from $F_4$ ($7\times 7$) is upsampled to $14\times 14$ via bilinear interpolation + $3\times 3$ Conv-BN-SiLU:
  $$\bar{F}_3 = \text{GAP}(F_3), \quad \bar{F}_{4,\text{up}} = \text{GAP}(\text{Up}(F_4))$$
  $$\mathbf{g} = \sigma\left(\mathbf{W}_{\text{gate}} [\bar{F}_3; \bar{F}_{4,\text{up}}]\right) \in [0, 1]^{B \times C \times 1 \times 1}$$
  $$F_3^{\text{fused}} = F_3 + \mathbf{g} \odot \text{Up}(F_4)$$

### 3.3 Parallel Hybrid Block & Gated Fusion: [`ParallelHybridBlock`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/parallel_hybrid_block.py#L229-L318)
- **Source:** [`asympt/models/parallel_hybrid_block.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/parallel_hybrid_block.py)
- **Resolution:** $28\times 28$, $C=128$.
- **CNN Branch:** 2 stacked [`DepthwiseSeparableConv`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/parallel_hybrid_block.py#L23-L57) layers ($3\times 3$ depthwise grouped conv + $1\times 1$ pointwise conv, BatchNorm, SiLU) with a residual skip ([`asympt/models/parallel_hybrid_block.py:L59-L93`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/parallel_hybrid_block.py#L59-L93)).
- **Transformer Branch:** 2 stacked `SwinTransformerBlock`s with alternating window shifts ($W=7$, heads=4, shift $\in \{0, 3\}$) ([`asympt/models/parallel_hybrid_block.py:L95-L170`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/parallel_hybrid_block.py#L95-L170)).
- **Gated Fusion:**
  $$\mathbf{u} = [F_{\text{CNN}}; F_{\text{Trans}}] \in \mathbb{R}^{B \times 2C \times H \times W}$$
  $$\mathbf{g} = \sigma\left(\mathbf{W}_2 \cdot \text{ReLU}\left(\mathbf{W}_1 \cdot \text{GAP}(\mathbf{u})\right)\right) \in [0, 1]^{B \times 2C \times 1 \times 1}$$
  $$F_{\text{fused}} = \text{Conv}_{1\times 1}\left(\left[\mathbf{g}_{\text{CNN}} \odot F_{\text{CNN}} \;;\; \mathbf{g}_{\text{Trans}} \odot F_{\text{Trans}}\right]\right)$$
  ([`asympt/models/parallel_hybrid_block.py:L172-L227`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/parallel_hybrid_block.py#L172-L227)).

### 3.4 Dual-Swin Bottleneck & FiLM Conditioning: [`DualSwinBlock`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/dual_swin_block.py#L17-L140)
- **Source:** [`asympt/models/dual_swin_block.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/dual_swin_block.py)
- **Resolution:** $14\times 14$, $C=256$, `num_heads=8`, `window_size=7`, `num_blocks=6` (v6 configuration; [`asympt/models/dual_swin_block.py:L40-L85`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/dual_swin_block.py#L40-L85)).
- **Global Context Vector (GCV):** $\text{GCV} = \text{GELU}(\text{LN}(\mathbf{W}_g \cdot \text{GAP}(F_{\text{bottleneck}}))) \in \mathbb{R}^{B \times 256}$ ([`asympt/models/dual_swin_block.py:L88-L94`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/dual_swin_block.py#L88-L94)).
- **FiLM Injection ([`GlobalContextInjector`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/dual_swin_block.py#L142-L219)):**
  $$\boldsymbol{\gamma} = \sigma(\mathbf{W}_\gamma \cdot \text{GCV}), \quad \boldsymbol{\beta} = \tanh(\mathbf{W}_\beta \cdot \text{GCV})$$
  $$F_{\text{enhanced}} = F_{\text{bottleneck}} \odot \boldsymbol{\gamma} + \boldsymbol{\beta}$$

### 3.5 Attention-Gated Decoder: [`AFNetDecoder`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/decoder.py#L227-L392)
- **Source:** [`asympt/models/decoder.py`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/decoder.py)
- **Attention Gates ([`AttentionGate`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/decoder.py#L77-L147)):** Computes spatial attention coefficients $\boldsymbol{\psi} \in [0, 1]$ from gating signals $\mathbf{g}$ to weight skip features:
  $$\boldsymbol{\psi} = \sigma\left(\mathbf{W}_\psi \left[\text{ReLU}\left(\mathbf{W}_g \mathbf{g} + \mathbf{W}_x \mathbf{x}_{\text{skip}}\right)\right]\right)$$
  $$\mathbf{x}_{\text{attended}} = \mathbf{x}_{\text{skip}} \odot \boldsymbol{\psi}$$
- **High-Resolution Skip ($112\times 112$):** Upsamples $F_1$ ($56\times 56, 64\text{ch}$) to $112\times 112$ with 32 channels and connects directly to `decoder2` ([`asympt/models/asympt.py:L155-L160`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/asympt.py#L155-L160), [`asympt/models/decoder.py:L289-L295`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/decoder.py#L289-L295)).
- **Deep Supervision Heads:**
  - `ds1`: Conv($256 \to 9$) at $28\times 28$, bilinearly upsampled to $224\times 224$ ([`asympt/models/decoder.py:L315`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/decoder.py#L315), [`L378-L383`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/decoder.py#L378-L383)).
  - `ds2`: Conv($128 \to 9$) at $56\times 56$, bilinearly upsampled to $224\times 224$ ([`asympt/models/decoder.py:L316`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/decoder.py#L316), [`L384-L389`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/asympt/models/decoder.py#L384-L389)).

---

## 4. Parameter and Dimension Reference Table (v6 Configuration)

Measured from the active model in [`AsymPT_Workflow.ipynb: Cell 6`](file:///c:/Users/Satgu/Documents/VS%20Code/AsymPT/AsymPT_Workflow.ipynb):

| Module Stage | Sub-component | Input Resolution | Channels In $\to$ Out | Parameter Count |
| :--- | :--- | :--- | :--- | :--- |
| **Encoder** | EfficientNet-B3 Backbone | $224\times 224$ | $3 \to (32, 48, 136, 384)$ | **10,103,336** |
| **Parallel Hybrid Block** | CNN + Swin + Gated Fusion | $28\times 28$ | $128 \to 128$ | **500,200** |
| **Dual Swin Bottleneck** | 6 Swin Blocks + GCV Generator | $14\times 14$ | $256 \to 256$ | **3,231,776** |
| **Decoder** | AFNetDecoder + Attention Skips | $14\to 28\to 56\to 112\to 224$ | $[256, 128, 64, 32] \to 9$ | **3,697,745** |
| **Projections & Context Fusion** | $1\times 1$ Projections, $F_4 \to F_3$ Gated Add, $112\times 112$ Skip | Multi-scale | Diverse | **1,014,464** |
| **Total Model** | **AsymPT Master Network** | $224\times 224$ | $3 \to 9$ | $\mathbf{18,547,521}$ |
