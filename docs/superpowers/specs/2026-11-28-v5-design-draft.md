# v5 design (DRAFT, for review)

Date: 2026-11-28. Status: approved direction; plan in `docs/superpowers/plans/2026-11-28-v5.md`. Runs in a second
Kaggle kernel (`AsymPT_v5.ipynb`, Drive folder `V5_150ep`) alongside the ablation kernel; a background Kaggle session
runs about 12 h, so D1 + D2 fit in one session and final18_v5 + scoring in the next.

## Why

v4 reaches 82.31 (native) / 83.06 (224²) on Synapse. The 2D models we compare against reach 83.63 (EMCAD), 84.14 (LUCF-Net)
and 84.90 (MERIT). LUCF-Net is also smaller (6.9M / 6.6G), so v4 cannot be sold on accuracy-per-parameter alone. v5 is
one pre-registered attempt to close the gap without giving up the paper's design idea: convolution at high resolution,
attention only at 28² and 14².

## What changes (two steps, each promoted only on held-out scans)

### D1: stronger convolutional encoder

- Replace EfficientNet-B3 with **ConvNeXt-Tiny, ImageNet-22k pretrained** (`convnext_tiny.fb_in22k_ft_in1k` in timm).
- Why ConvNeXt and not PVTv2-B2 (MERIT, EMCAD): PVTv2 uses attention at 56², which contradicts the paper's design idea.
  ConvNeXt is pure convolution, so the idea stays intact, and 22k pretraining matters most with only 18 training scans.
- Interface: ConvNeXt-T stages come out at 56² (96 ch), 28² (192), 14² (384) and 7² (768), the same grid as f1..f4 now.
  Only the 1×1 projections change. The 112² skip stays derived from f1, as in v4 (the real 112² skip was not promoted).
- Expected size: about 38M parameters (EfficientNet-B3's ~10M swapped for ConvNeXt-T's 27.8M, checked in timm 1.0.28:
  channels 96/192/384/768 at strides 4/8/16/32). That is still well below
  TransUNet (105M), M3-TransUNet (117M) and MERIT (148M). FLOPs will be measured, not guessed.
- Encoder learning rate stays 0.1× the head (v4 recipe). No other recipe change.

### D2: gallbladder-aware sampling (on top of the D1 winner)

- Training slices containing gallbladder are drawn 3× as often (WeightedRandomSampler, factor fixed now, not tuned).
  Gallbladder is in 228/2211 slices (10%), so it rises to about 25% of draws. Epoch length stays the same.
- Why: gallbladder (60.79) is v4's weakest organ, and the 2026-11-08 analysis traced its failures to data scarcity.

## Selection rule (frozen before any training)

Same rule as the upright decision:

- D1: train `dev15_convnext` on the 15 development scans; compare its mean held-out Dice over epochs 135/140/145/150 with
  v4's upright development model (85.26). Promote if the gain is at least +0.5.
- D2: same comparison against whichever model won D1 (85.26 or the D1 value). Promote if at least +0.5.
- Then train `final18_v5` on all 18 scans with the promoted changes, report its last epoch, score it once on test.
- If neither step is promoted, there is no v5 and v4 stays the headline. No other change is tried.
- Never pick by test score. Never pick by the peak epoch.

## Budget (T4)

| Stage | Estimate |
|---|---|
| `dev15_convnext` (150 epochs) | ~4.5 h (encoder is heavier; measured on the first epochs) |
| `dev15_gbsample` | ~3.5–4.5 h, depending on the D1 result |
| `final18_v5` | ~5–6 h |
| Test scoring (CPU) | ~1 h |

About 15 GPU-hours, or one to two Kaggle sessions.

## Decisions (user, 2026-11-28)

1. **If v5 is promoted, the ablations (A1–A6) and ACDC (C1) are rerun on v5**, so every table describes the headline
   model (about 22 more GPU-hours). If v5 is not promoted, the v4 runs already in progress are the final ones.
2. **Order:** D1 runs as soon as it is implemented (a Colab account can run it alongside the Kaggle ablation session),
   so the v5 decision is known before more GPU time goes into v4-only runs.

## Still open

- **Shorter schedule (optional D3).** Held-out Dice peaked early (dev upright 86.00 at epoch 85 vs 85.13 at 150; H1 86.33
  at epoch 55). A 100-epoch schedule could be tested under the same +0.5 rule. Not included by default.
