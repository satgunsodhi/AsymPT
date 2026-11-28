# Encoder study (supplementary)

An additional experiment run after the main results, kept here for completeness. It is not part of the paper's
results. Inside the notebook and the docs it is called "v5". The headline model is still v4.

**What it tests.** Two changes to v4, each adopted only if it raises held-out Dice by at least 0.5 points (mean of
epochs 135–150 on case0033, case0031 and case0010). The rule is the same as for the upright decision.

- **D1:** a ConvNeXt-Tiny encoder (ImageNet-22k pretrained) in place of EfficientNet-B3. Attention still runs only
  at 28² and 14².
- **D2:** gallbladder slices sampled 3× as often during training.

| Step | Held-out Dice | Compared with | Adopted |
|---|---|---|---|
| D1 ConvNeXt-Tiny encoder | 86.46 | 85.26 (v4) | yes |
| D2 gallbladder ×3 sampling | 85.76 | 86.46 (D1) | no |

**Test set** (12 volumes, native 512² grid, single forward pass):

| Model | Dice | Dice at 224² | HD95 (vox) | Params | GFLOPs |
|---|---|---|---|---|---|
| v4 | 82.31 | 83.06 | 7.97 | 20.13M | 30.01 |
| ConvNeXt-Tiny encoder (`final18_v5`) | 82.10 | 82.90 | 11.34 | 38.03M | 37.14 |

The paired per-case difference is −0.22 (SE 0.47, 6 of 12 cases better). The larger encoder improves held-out Dice
but not test Dice, at 1.9× the parameters, so v4 stays the headline.

**Files**

- `AsymPT_Encoder_Study.ipynb`: the Kaggle notebook that trained and scored the models (Drive folder `V5_150ep`,
  output folder `outputs/v5`).
- `design.md`, `plan.md`: the design and the implementation plan.
- `results/`: training logs, the decision file `v5_choice.json`, test scores, per-case scores and model profiles.

The encoder option (`AsymPT(encoder_name='convnext_tiny')`) and the sampler (`organ_weighted_sampler`) stay in the
`asympt` package. Both are off by default, so v4 is unchanged.
