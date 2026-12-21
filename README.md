<div align="center">

# AsymPT

**Asymmetric Parallel Transformer for multi-organ CT segmentation**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
[![Weights](https://img.shields.io/badge/weights-latest%20release-2ea44f)](https://github.com/satgunsodhi/AsymPT/releases/latest)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25392220-blue)](https://doi.org/10.5281/zenodo.25392220)

</div>

AsymPT is a 2D hybrid CNN–Transformer for medical image segmentation. It places each kind of layer where it pays
off: a convolutional encoder throughout, with self-attention added only at the two coarsest scales, as a Swin
branch working beside a convolution branch at 28² (fused by a learned gate) and as a stack of Swin blocks at the
14² bottleneck, where global context matters most. With 20.1M parameters it is about a fifth of the size of TransUNet.

**Authors:** Satgun Singh Sodhi and Dega Nagaraju (corresponding author), School of Computer Science and
Engineering, Vellore Institute of Technology, Vellore, India.

**Highlights**

- **82.31 Dice** on Synapse (8 organs, native 512² grid) for the headline model at 224², and **83.62** for the same
  network at 336² input, reported as a separate row.
- **A held-out protocol:** model choices made on held-out training volumes (apart from the removal of mirror flips,
  described in the paper), the last epoch used, each model scored once on the test set, single forward pass.
- **Released weights** for all reported models, and the **executed notebook of every training session**, so each
  number in this README can be traced to the run that produced it.

---

## Results

Synapse multi-organ CT, 12 standard test volumes, per-case 3D Dice (%) at the native 512² label grid; ± is the
standard deviation over the 12 cases.

| Model | Input | Dice ↑ | HD95 (voxels) ↓ | Params | GFLOPs | Weights |
|---|---|---|---|---|---|---|
| **AsymPT v4** (headline) | 224² | **82.31 ± 5.64** | **7.97** | 20.1M | 30.0 | [`asympt_v4_upright_224.pth`](https://github.com/satgunsodhi/AsymPT/releases/latest) |
| AsymPT, 336² input (separate row) | 336² | 83.62 ± 6.04 | 9.35 | 20.1M | 67.7 | [`asympt_upright_336.pth`](https://github.com/satgunsodhi/AsymPT/releases/latest) |
| AsymPT v3 (earlier run, disclosed) | 224² | 81.41 ± 4.94 | 15.52 | 20.1M | 30.0 | [`asympt_v3_224.pth`](https://github.com/satgunsodhi/AsymPT/releases/latest) |

| Dice per organ | Aorta | Gallbladder | L. kidney | R. kidney | Liver | Pancreas | Spleen | Stomach |
|---|---|---|---|---|---|---|---|---|
| **v4** (224²) | 88.11 | 60.79 | 88.39 | 84.31 | 95.24 | 70.25 | 88.06 | 83.33 |
| 336² | 90.79 | 61.77 | 89.34 | 85.40 | 95.98 | 73.01 | 89.11 | 83.56 |

**From v3 to v4.** v4 trains without random 90° rotations (small rotations of up to ±20° instead): the Synapse slices
all share one orientation, so 90° turns only show the model poses it never meets. The change was adopted by a rule fixed before training, on held-out training volumes
only (+1.50 Dice there). On the test set it adds **+0.90** Dice (paired SE 0.34, 10 of 12 cases improved), and 336²
input adds a further **+1.31** (SE 0.30, 11 of 12).

### Ablations

Each variant changes one part of v4, is trained on all 18 training volumes with the v4 recipe, and is scored once
(native 512² grid). Δ is the paired per-case difference from v4, with its standard error.

| Variant | Params | GFLOPs | Dice | Δ (SE) | Cases better | HD95 (vox) |
|---|---|---|---|---|---|---|
| **v4** | 20.13M | 30.01 | **82.31** | – | – | **7.97** |
| A1 no attention at 28² | 19.67M | 29.27 | 82.46 | +0.15 (0.26) | 7/12 | 9.84 |
| A2 conv bottleneck at 14² | 20.10M | 29.95 | 81.45 | −0.86 (0.28) | 3/12 | 8.73 |
| A3 no self-attention | 19.64M | 29.21 | 81.34 | −0.98 (0.51) | 3/12 | 8.35 |
| A4 concatenation, no gate | 20.11M | 30.01 | 81.96 | −0.35 (0.49) | 5/12 | 9.30 |
| A5 no global context vector | 19.80M | 30.01 | 82.16 | −0.15 (0.27) | 4/12 | 8.48 |
| A6 112² skip from the stem | 20.11M | 29.56 | 82.83 | +0.52 (0.31) | 8/12 | 8.76 |

Attention at 14² carries most of the gain; the 28² attention branch leaves Dice unchanged but lowers HD95. A6 was
a headline candidate under the held-out rule and was not adopted (84.83 vs 85.26 held-out Dice).

### ACDC (cardiac MRI)

The v4 recipe, unchanged apart from 4 classes and per-slice intensity standardisation, on the MT-UNet split of ACDC
(70 / 10 / 20 patients, 40 test volumes): **90.18 ± 3.44** mean Dice (RV 88.56, Myo 87.16, LV 94.84).

All logs and per-case scores: [`outputs/ablation_acdc/`](outputs/ablation_acdc/).

### Comparison with published models

| Model | Type | Dice ↑ | Params | FLOPs |
|---|---|---|---|---|
| U-Net | 2D | 76.85 | 34.5M | 65.5G |
| TransUNet | 2D | 77.48 | 105.3M | 38.5G |
| UNETR | 3D | 78.35 | 92.5M | 75.8G |
| Swin-Unet | 2D | 79.13 | 27.1M | 5.9G |
| MISSFormer | 2D | 81.96 | 35.5M | 7.3G |
| **AsymPT v4** | **2D** | **82.31** | **20.1M** | **30.0G** |
| Swin UNETR | 3D | 83.48 | 62.8M | 384.2G |
| AsymPT, 336² input | 2D | 83.62 | 20.1M | 67.7G |
| EMCAD (PVT-EMCAD-B2) | 2D | 83.63 | 26.8M | 5.6G |
| LUCF-Net | 2D | 84.14 | 6.9M | 6.6G |
| MERIT (Cascaded) | 2D | 84.90 | 147.9M | 33.3G |

<sub>Dice from each model's paper (U-Net as reported by Swin-Unet; UNETR and Swin UNETR as retrained by UNETR++).
Parameters and FLOPs: U-Net to MISSFormer from M3-TransUNet (224² input), 3D models from UNETR++, the rest from their
own papers. Profilers differ and many count a multiply-add as one FLOP where AsymPT's count uses two, so FLOPs are
indicative only.</sub>

Full tables (HD95, 224² scores, per-case results, the earlier runs v2 and v3, remaining failure cases):
[`docs/EVALUATION_AND_BENCHMARKS.md`](docs/EVALUATION_AND_BENCHMARKS.md).

> [!NOTE]
> Figures of 87.88% and 88.44% Dice from early development runs were inflated: slice-pooled 2D Dice that counted
> organ-free slices as perfect, on checkpoints selected on the test set. They are kept in the docs as history and are
> not comparable with the numbers above.

---

## Architecture

<p align="center">
  <img src="docs/figures/architecture.png" alt="AsymPT architecture: EfficientNet-B3 encoder; parallel hybrid block at 28×28 (convolution and Swin branches fused by a channel-wise gate) feeding the decoder as a skip; Swin bottleneck at 14×14 with context gate and global context conditioning; attention-gated decoder to a 9-class 224×224 mask" width="820">
</p>

<p align="center"><sub>Blue: convolution · orange: Swin self-attention · grey: gating / conditioning. Shapes for a 224² input.</sub></p>

| Stage | Resolution | What it does |
|---|---|---|
| **Encoder** | 112² → 7² | EfficientNet-B3 (ImageNet weights), convolution only. Its features F1–F4 at 56², 28², 14² and 7² are projected by 1×1 convolutions. |
| **Parallel hybrid block** | 28² | A convolution branch (2 depthwise-separable blocks with a residual) and an attention branch (2 Swin blocks, 4 heads, 7×7 windows) run side by side on the 28² features. A channel-wise gate weighs and fuses them. The result is the decoder's 28² skip. |
| **Swin bottleneck** | 14² | The 7² features are upsampled and added to the 14² features through a learned gate; 6 Swin blocks (8 heads, 7×7 windows) follow. Their pooled output, a global context vector, rescales and shifts the bottleneck features (FiLM) and gates them again on entry to the decoder. |
| **Decoder** | 14² → 224² | Four 2× upsampling steps, each fusing an attention-gated skip (hybrid block at 28², F1 at 56², upsampled F1 at 112²) with two 3×3 convolutions; a small head (3×3, then 1×1 convolution) gives the 9 class maps. Auxiliary heads at 28² and 56² add deep supervision during training only. |

Attention is used only at 28² and 14², where a 7×7 attention window already spans a quarter and a half of the image
width and costs little; the high-resolution stages stay convolutional.

Training loss: Dice + label-smoothed cross-entropy + focal + boundary loss (ramped in from epoch 10 to 60). Details:
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/LOSSES_AND_TRAINING.md`](docs/LOSSES_AND_TRAINING.md).

---

## Quick start

```bash
git clone https://github.com/satgunsodhi/AsymPT.git
cd AsymPT
pip install -r requirements.txt

# headline weights (81 MB)
curl -LO https://github.com/satgunsodhi/AsymPT/releases/latest/download/asympt_v4_upright_224.pth
```

```python
import torch
from asympt.models.asympt import AsymPT
from asympt.utils.eval3d import model_kwargs_from_checkpoint

ckpt = torch.load('asympt_v4_upright_224.pth', map_location='cpu', weights_only=True)
model = AsymPT(pretrained=False, use_deep_supervision=True, **model_kwargs_from_checkpoint(ckpt))
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

x = torch.randn(1, 3, 224, 224)        # slices z-1, z, z+1 of a CT volume
logits = model(x)['seg']               # [1, 9, 224, 224]: background + 8 organs
```

The release files hold the EMA weights of the last epoch, already applied, with the input mode and size recorded;
they need `--no-use_ema` in the scripts below.

| File | Model | Input | Dice | SHA-256 |
|---|---|---|---|---|
| `asympt_v4_upright_224.pth` | v4 (headline) | 224² | 82.31 | `c8f44d5a5b50fbd1d2d3a712e0c05b784c84c8b6c9b92df4f6dd15da993bc919` |
| `asympt_upright_336.pth` | 336² input | 336² | 83.62 | `267298e2719582bd5f2b0928625969527378cc6ac81da3cd6642137b1e244133` |
| `asympt_v3_224.pth` | v3 (earlier run) | 224² | 81.41 | `994aefebc2c6bbe22cd31d81e57a640d81dcadf2e613eab8561bbc0ba593591f` |

### Evaluate on the Synapse test set

```bash
python evaluate.py --checkpoint asympt_v4_upright_224.pth --no-use_ema \
  --data_dir /path/to/synapse --split test --save_predictions
```

Writes `summary.csv` (mean Dice and HD95 at the model grid and at native 512², plus per-organ means),
`per_case_224.csv` / `per_case_native.csv`, and with `--save_predictions` the predicted volumes. Scoring is the shared
protocol in `asympt/utils/eval3d.py`; `--post` selects optional post-processing (none by default).

### Segment your own scans

```bash
# one NIfTI volume, with an overlay image
python inference.py --checkpoint asympt_v4_upright_224.pth --no-use_ema \
  --image /path/to/scan.nii.gz --save_overlay

# a folder of images (.nii, .nii.gz, .png, .jpg, .npy, .npz)
python inference.py --checkpoint asympt_v4_upright_224.pth --no-use_ema \
  --input_dir /path/to/images/ --output_dir ./results --save_mask
```

### Train

```bash
python train.py --config configs/config.yaml --data_dir /path/to/synapse
```

<details>
<summary>Hyperparameters (the recipe used by every reported run)</summary>

| Hyperparameter | Value | Notes |
|---|---|---|
| `lr` | `3e-4` | AdamW, non-encoder parameters |
| `encoder_lr_scale` | `0.1` | encoder learning rate 3e-5 |
| `weight_decay` | `1e-4` | |
| `batch_size` | `12` | one T4 (16 GB) |
| `warmup_epochs` | `15` | linear warmup, then cosine to `lr_eta_min = 1e-5` |
| `swin_num_blocks` | `6` | Swin blocks in the bottleneck |
| `dice_weight` / `ce_weight` | `1.5` / `1.0` | cross-entropy with `label_smoothing = 0.05` |
| `focal_weight` | `0.3` | |
| `boundary_weight` | `0.5` | distance-transform boundary loss, ramped in over epochs 10–60 |
| `class_weights` | `[0.7, 2.0]` | square-root frequency weights, clamped |
| deep supervision | `1.0 / 0.4 / 0.2` | main / auxiliary heads, training only |
| `ema_decay` | `0.999` | evaluation uses the EMA weights |
| `amp`, `grad_clip` | `True`, `1.0` | |

`train.py` defaults to 350 epochs with early stopping (`patience = 50`); the reported runs train a fixed 150 epochs
and use the last one.

</details>

---

## Reproducing the results

| What | Where |
|---|---|
| v4 and the 336² model | [`AsymPT_Orientation_Resolution.ipynb`](AsymPT_Orientation_Resolution.ipynb) → [`outputs/orientation_resolution/`](outputs/orientation_resolution/) |
| v3 (and v2) | [`AsymPT_Workflow.ipynb`](AsymPT_Workflow.ipynb) → [`outputs/retrain_run_v3/`](outputs/retrain_run_v3/), [`outputs/retrain_run/`](outputs/retrain_run/) |
| Executed notebooks of every session | [`runs/`](runs/MANIFEST.md) |

Both notebooks install `asympt` at a pinned commit, train the development models (15 volumes, 3 held out for the
model choices) and the final model on all 18 training volumes, then score the 12 test volumes once. They resume across
12-hour GPU sessions through Google Drive. They are kept as they ran: on Kaggle they read a `GITHUB_TOKEN` secret
(the repository was private then; it is no longer needed: `pip install git+https://github.com/satgunsodhi/AsymPT.git@<commit>`)
and `GDRIVE_*` secrets for the resume state. Run elsewhere, they skip Drive and read `./data/synapse`.

The v4 run spanned nine sessions; [`runs/MANIFEST.md`](runs/MANIFEST.md) lists each one, the stitched record of all
of them, and the edits made to the repository copy of the v3 notebook after its run.

---

## Repository layout

```
asympt/            the installable package
  models/          AsymPT, Parallel Hybrid Block, Dual-Swin bottleneck, decoder, encoder
  datasets/        Synapse slice datasets (3 adjacent slices, held-out split helpers)
  utils/           losses, EMA, 3D per-case scorer (eval3d), training loops, profiling, visualisation
configs/           training configuration
docs/              architecture, data, training, evaluation, API reference, development diary
outputs/           results CSVs and logs of the reported runs
runs/              executed notebooks of every session
tests/             pytest suite (python -m pytest)
train.py · evaluate.py · inference.py · test_model.py
AsymPT_Orientation_Resolution.ipynb · AsymPT_Workflow.ipynb
```

Documentation index: [`docs/README.md`](docs/README.md).

---

## References

1. Chen, J., et al. (2021). *TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation*. [arXiv:2102.04306](https://arxiv.org/abs/2102.04306)
2. Liu, Z., et al. (2021). *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*. ICCV 2021. [arXiv:2103.14030](https://arxiv.org/abs/2103.14030)
3. Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML 2019. [arXiv:1905.11946](https://arxiv.org/abs/1905.11946)
4. Kervadec, H., et al. (2019). *Boundary loss for highly unbalanced segmentation*. MIDL 2019. [arXiv:1812.07032](https://arxiv.org/abs/1812.07032)
5. Cao, H., et al. (2021). *Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation*. [arXiv:2105.05537](https://arxiv.org/abs/2105.05537)

## Use of AI tools

Parts of the code and of the paper's text were developed with the assistance of generative AI tools; see the Methods of
the paper for the statement.

## Citation

```bibtex
@software{sodhi2026asympt,
  author  = {Sodhi, Satgun Singh and Nagaraju, Dega},
  title   = {{AsymPT}: Asymmetric Parallel Transformer for Medical Image Segmentation (code, trained weights and results)},
  year    = {2026},
  version = {1.1.0},
  doi     = {10.5281/zenodo.25392220},
  url     = {https://github.com/satgunsodhi/AsymPT}
}
```

## License

[MIT](LICENSE) © 2026 Satgun Singh Sodhi
