# AsymPT ablations, real 112² skip and ACDC — design

Date: 2026-11-26. Status: approved and implemented. Runs are in progress (see "Run log" at the end).

## Why

The paper uses a single dataset (Synapse) and, as its own Limitations section says, measures none of its
architectural components. These runs supply that evidence: one measurement per component, and a second, standard
dataset. They also test one new change, a real 112² encoder skip, which becomes the headline model only through the
held-out rule below.

## Goals

1. Measure what each part of AsymPT contributes, above all the paper's thesis that attention pays off only at 28² and
   14².
2. Test the real 112² skip once. Choose the headline model on held-out scans only.
3. Show that the method generalises to a second, standard dataset (ACDC cardiac MRI).
4. Stay within the budget: 30 h of Kaggle T4 plus 3 Colab accounts × 5 h (about 45 GPU-hours).

## Non-goals

- New hyperparameters, longer schedules, other seeds, 336² ablations, or 3D variants.
- Retraining the published baselines. Comparisons use published numbers, as before.
- Paper edits. They come after the results, as a separate task.

## Anti-goals (would make the work worthless even if it runs)

- Any test-time augmentation (AGENTS.md). Every score is single-pass `model(x)`.
- Choosing or promoting a model by its test score. The headline swaps only through the held-out rule below.
- Tuning anything per ablation. Every variant uses the v4 recipe unchanged.
- Changing v4's behaviour. Every new switch defaults to v4 and must pass the fingerprint check.
- A messy public repo. One clean notebook, with outputs in one folder.

## Approaches considered

- **A. Sequential:** decide the skip first, then run all ablations and ACDC on the winning architecture. This is
  clean, but the first decision blocks everything else, which wastes a session.
- **B. One reference, parallel (chosen):** every ablation is a single change from v4, the published headline model,
  and the real skip is one of those rows. All runs can start immediately and two can share a T4×2 session. The
  headline decision still runs separately on held-out scans. Only ACDC waits for it.
- **C. Ablations on held-out scans only:** cheaper (15 volumes, no test scoring), but only 3 scans make the
  differences noisy, and reviewers expect ablation tables on the test set.

## Runs

All Synapse runs use 224² input, seed 42, the v4 "upright" recipe (`AsymPT_Orientation_Resolution.ipynb`, O2
settings), 150 epochs, and the EMA weights from the last epoch.

| ID | Data | Change from v4 | Purpose |
|----|------|----------------|---------|
| H1 `dev3s_skip` | 15 dev vols, held-out case0033/0031/0010 | real 112² skip | headline decision |
| A1 `abl_no_attn28` | all 18 | 28² hybrid block keeps only its CNN branch (no transformer branch, no gate) | attention at 28² |
| A2 `abl_no_attn14` | all 18 | Swin bottleneck replaced by residual conv blocks of similar parameter count; GCV taken from the global average of their output | attention at 14² |
| A3 `abl_no_attn` | all 18 | A1 + A2: no self-attention (no Transformer at 28² or 14²); the decoder attention gates, `f4_gate` and the GCV FiLM remain | the thesis as a whole |
| A4 `abl_no_gate` | all 18 | gated fusion becomes ungated concatenation + the same fusion conv | the gate |
| A5 `abl_no_gcv` | all 18 | GCV removed at both uses: `GlobalContextInjector` → identity, decoder FiLM off (`gcv=None`) | the global context vector |
| A6 `abl_skip_stem` | all 18 | real 112² skip | the new change, tested once |
| C1 `acdc` | ACDC 70 train / 10 val / 20 test patients | headline architecture, `num_classes=4`, MRI normalisation | second dataset |

About 3–4 h per run (v3/v4 logs: 71–95 s per epoch on T4). Eight runs come to about 28 h, leaving room for
restarts.

### Headline rule (frozen before H1 trains)

v4's development run (`dev3s_upright`) had a mean held-out Dice of **85.26** over epochs 135/140/145/150.
- If H1's mean over the same epochs is **≥ 85.76** (+0.5, the same margin as the upright decision), the skip is
  promoted. A6 then becomes the new headline model, and C1 uses the skip.
- Otherwise v4 stays the headline, and A6 is reported only as an ablation row.

The decision is written to `skip_choice.json` before any test score is computed. A6 is scored on the test set
whichever way the decision goes, and that score is reported as it is.

## Package changes (`asympt/`), behind flags whose defaults equal v4

`AsymPT(...)` gains:
- `skip_112_source='f1_upsample' | 'stem'`. `'stem'` adds encoder `out_indices` 0 (24 ch, stride 2, 112²), with a
  1×1 conv + BN + SiLU to 32 ch, replacing `skip_112_proj`.
- `attn_28=True`. With `False`, `ParallelHybridBlock` runs only its CNN branch.
- `attn_14=True`. With `False`, a conv bottleneck replaces `DualSwinBlock`.
- `fusion='gate' | 'concat'`.
- `use_gcv=True`.

Defaults must give a bit-identical v4: same parameter count (20,129,745), same state-dict keys, and the same
fingerprint output as the earlier check. Tests in `tests/` cover each flag's output shape and the v4 default.

Add a dataset module, `asympt/datasets/acdc.py`: 2D slices with 3 adjacent-slice input and edge replication, per-slice
z-score intensity normalisation, resizing to 224², and 3D volume evaluation for each class.

## ACDC protocol

- **Data (checked 2026-11-26):** the preprocessed ACDC from MT-UNet, Zenodo record 15038913, `ACDC.zip`
  (110.7 MB, md5 `d49b5659caeb41ec4baa178a3fa46a9c`, sha256
  `6d67069f9a2360af757dea40144b1ea64cd31cee7e015a13f8a2eb1ac59a2b1c`). The notebook downloads it directly, with no
  Kaggle upload, and checks the hash.
  - It is byte-identical (all 1,526 npz files and the 3 split lists) to the Google Drive `ACDC.zip` that
    CASCADE, EMCAD and MERIT link to, so our numbers use the same data as theirs.
  - The underlying ACDC is CC BY-NC-SA 4.0 (non-commercial research use). Bernard et al., TMI 2018, must be cited.
- **Split:** taken from the zip's `lists_ACDC`. The 100 original training patients split 70/10/20: 1,304 training slices,
  182 validation slices, and 40 test volumes (ED and ES of 20 patients). Patient IDs are disjoint across splits.
- **Format:** images are 224² and scaled to [−1, 1]. Training items are single 2D slices
  (`case_XXX_slice{ED,ES}_k.npz`). Test items are volumes (`case_XXX_volume_{ED,ES}.npz`, about 10 slices, uint8 labels
  0–3).
- **Verified against the official labels (2026-11-26):** the official labels come from the Kaggle mirror
  `ipythonx/automated-cardiac-diagnosis` of the Creatis release, which includes LICENSE_TERMS.md. The preprocessing is
  an in-plane transpose plus a centre crop or pad to 224², with **no resampling**. All 40 test volumes are
  voxel-identical to the official ground truth, with ED/ES frames as in each patient's Info.cfg and no label voxel
  lost to the crop. The 20 training slices of patient001 match too. So scoring on this 224² grid is scoring at native
  pixel spacing, the same as the baselines.
  - The 3 adjacent-slice input is rebuilt from neighbouring slice files (same case, phase, k±1, edge replicated).
  - Intensity is used as provided: the [−1, 1] scaling replaces the CT window. Map it to the encoder's input range the
    way the Synapse pipeline does.
- Classes: RV, Myo, LV. Report 3D Dice per class and the mean, plus HD95 if cheap.
- The v4 recipe is unchanged apart from class count and intensity handling. The 10 validation patients are only logged
  and do not select anything. Last-epoch EMA. The test set is scored once.
- Published comparison numbers must be checked in each paper's full text ([[reference-reliability]]). MT-UNet's README
  warns that earlier works used different ACDC partitions and compared them directly, so quote only papers that state
  this split, or flag the ones that don't. Not on Kaggle in this form: `anhoangvo/acdc-dataset` uses the official
  100/50 split (h5), and `ipythonx/automated-cardiac-diagnosis` is the raw official release.

## Compute schedule

- Kaggle T4×2: two runs per session, one process per GPU, if a probe confirms that RAM and CPU hold up. Sessions:
  {H1, A6}, {A1, A2}, {A3, A4}, {A5, C1}. That is about 16 quota hours, or about 28 h on one GPU per session.
- Colab accounts take any run that does not fit, resuming from Drive state as the orientation notebook does.
- Finally, one scoring session (CPU is fine): native-grid and 224² Dice and HD95 for A1–A6, paired per-scan differences
  against `per_case_v4_native.csv` with standard errors, parameters and GFLOPs for each variant, and ACDC test scores.

## Deliverables

- `AsymPT_Ablation_ACDC.ipynb`, built like the orientation notebook (stages, Drive resume, frozen decision cell,
  scoring section, status). Pinned to the package commit.
- `outputs/ablation_acdc/`: logs, `skip_choice.json`, per-case CSVs, ablation table, ACDC table, profiles.

## Left to the builder

- The exact conv-bottleneck design for A2. Match its parameter count roughly and record the count.
- How the [−1, 1] ACDC intensities are fed to the encoder (matching what the Synapse pipeline does).
- The probe for running two GPUs in one session, and the fallback.

## Paper notes for the ablation results

For the write-up after the runs (no paper edits in this work):

- **A2 is not a pure attention-only swap.** `ConvBottleneck` has no stochastic depth, while the Swin bottleneck it
  replaces uses drop_path rising linearly from 0 to 0.15 over its 6 blocks. It also has no pre/post LayerNorm (it
  uses BatchNorm inside each of its 4 residual blocks). State both differences next to the A2 row.
- **Parameter counts differ by variant** (measured at 224², 9 classes, from `AsymPT(...)` on this branch; v4 =
  20,129,745): A1 19,665,129 (464,616 lighter), A2 20,104,737 (25,008 lighter), A3 19,640,121 (489,624 lighter),
  A4 20,113,073 (16,672 lighter), A5 19,799,761 (329,984 lighter), A6 20,112,081 (17,664 lighter). The scoring cell
  writes the same counts, with GFLOPs, to `ablation_profile.csv`; report them beside each effect.
- **ACDC HD95 is in voxels of an anisotropic grid** (in-plane pixels of roughly 1.4–1.7 mm, several mm between
  slices), so it is not comparable with HD95 in mm from other papers. Compare methods on Dice, and label HD95 as
  voxels if it is shown at all.
- **ACDC intensity** is per-slice z-scored (the Synapse pipeline's `_prep`), applied to the provided [−1, 1] images.

## Run log

Every stage runs from `AsymPT_Ablation_ACDC.ipynb`, pinned to package commit 4331596, with state kept in the Drive folder
`Ablation_ACDC_150ep`. Start each session from the Kaggle or Colab UI: a session started from the CLI cannot read the
notebook secrets and fails when it authenticates to Drive.

- **2026-11-27, SMOKE:** passed end to end. v4 re-scored 82.31 native / 83.06 at 224, the same as published.
- **2026-11-27, Kaggle session 1 (10.9 h, no errors):** H1, A6 and A1 complete; A2 paused at epoch 84/150 (session
  budget); A3, A4, A5 and C1 not started.
- **Headline decision (frozen in `skip_choice.json` before any test scoring):** H1 held-out mean over epochs
  135/140/145/150 = **84.83** vs v4 85.26 (gain −0.43, threshold +0.5). **The skip is not promoted.** v4 stays the
  headline, A6 is reported only as an ablation row (scored once on the test set, whatever it scores), and C1 uses v4.
  For the write-up: H1 peaked at 86.33 at epoch 55 and then drifted down to 84.69 at epoch 150. The rule uses
  only the last epochs, so the peak selects nothing.

### Remaining

| Stage | Left | Estimate |
|---|---|---|
| A2 `abl_no_attn14` | epochs 85–150 | about 1.4 h |
| A3 `abl_no_attn`, A4 `abl_no_gate`, A5 `abl_no_gcv` | 150 epochs each | about 3.1 h each |
| C1 `acdc` | 150 epochs | about 2 h (1,304 training slices against 2,211 for Synapse) |
| Scoring | all test sets, on CPU, once training is finished | gated by `SCORE_BUDGET_H` = 3.0 |

The next Kaggle session (`RUN_ONLY = None`) takes A2, A3, A4 and part of A5. A Colab account can run C1 at the same
time with `RUN_ONLY = 'C1'`, because the Kaggle session won't reach C1. Never run the same stage in two sessions at once.
