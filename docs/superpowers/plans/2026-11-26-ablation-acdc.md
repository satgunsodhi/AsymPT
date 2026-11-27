# AsymPT ablations, real 112² skip and ACDC — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the architecture switches, an ACDC dataset and per-class scoring to the `asympt` package, and build `AsymPT_Ablation_ACDC.ipynb`. The notebook trains H1, A1–A6 and C1 on Kaggle or Colab and produces the ablation and ACDC tables.

**Architecture:** Five constructor flags on `AsymPT`. Each defaults to v4 and builds no extra modules at its default, so v4's construction order, RNG use, state-dict keys and parameter count (20,129,745) stay identical. A golden fingerprint test, written before any change, proves this. ACDC reuses `SynapseSliceDataset` caching, `Adj3` and the augmentation through a subclass. Scoring gains a `classes` argument. The notebook copies the structure of `AsymPT_Orientation_Resolution.ipynb` (Drive resume, a frozen decision cell, one scoring section).

**Tech Stack:** Python 3.12, PyTorch, timm `efficientnet_b3`, pytest, medpy, nbformat; Kaggle and Colab T4.

**Spec:** `docs/superpowers/specs/2026-11-26-ablation-acdc-design.md`

**Deviation from the spec:** the optional two-runs-per-T4×2-session mode is dropped (the spec allowed falling back to one GPU). It would need the stage logic moved out of the notebook into subprocess scripts, and the budget doesn't need it: 8 runs × about 3–4 h ≈ 28 h, against 30 h of Kaggle plus 3 × 5 h of Colab. Parallelism comes from `RUN_ONLY` across accounts instead.

## Global Constraints

- No test-time augmentation anywhere: every score is single-pass `model(x)` (AGENTS.md).
- v4 recipe unchanged for every run: `RT`, `LOSS`, `DS_WEIGHTS`, `SWIN_BLOCKS=6`, `BATCH=12`, and `AUG['upright'] = dict(mirror_flips=False, rot90=False, small_rotation_deg=20.0)`, copied verbatim from `AsymPT_Orientation_Resolution.ipynb` cell 6. Seed 42, 150 epochs, last-epoch EMA.
- With default flags, `AsymPT()` has exactly 20,129,745 parameters, the same state-dict keys and shapes as now, and the same seeded output (Task 1 fingerprint).
- Headline rule, frozen before H1 trains: the mean held-out Dice of `dev3s_skip` over epochs (135, 140, 145, 150) must be ≥ 85.76 (v4's `dev3s_upright` 85.26 + 0.5). The decision goes to `skip_choice.json` before any test score is computed.
- A6 is scored on the test set whatever the decision. Never promote by test score.
- ACDC data: Zenodo record 15038913 `ACDC.zip`, md5 `d49b5659caeb41ec4baa178a3fa46a9c`, sha256 `6d67069f9a2360af757dea40144b1ea64cd31cee7e015a13f8a2eb1ac59a2b1c`. Split from `ACDC/lists_ACDC/{train,valid,test}.txt` (1304 / 182 / 40 items). Score on the 224² grid, classes 1=RV, 2=Myo, 3=LV.
- Outputs go to `outputs/ablation_acdc/`. Drive folder `Ablation_ACDC_150ep`. The repo is public: no tokens, Drive IDs or account names in committed files.
- Commits use the project's normal style with **no** co-author or attribution lines. Pushing needs the user's go-ahead (Task 8).

## Review Focus

1. **Loading v4 and v3 checkpoints after the change.** `eval_model(final18_upright_last.pth)` must rebuild v4 with no missing or unexpected keys, because the checkpoint config has no flag keys. Test: `test_old_checkpoint_config_loads_strict` (Task 4).
2. **Rebuilding a variant from its checkpoint.** A model saved with `attn_14=False` must come back as the same variant, not as v4 with shape errors. Test: `test_variant_round_trips_through_checkpoint_config` (Task 4).
3. **ACDC neighbour slices crossing phases or patients.** `Adj3` must not mix ED and ES or two patients. Test: `test_acdc_adj3_neighbours_stay_in_volume` (Task 6).
4. **A corrupted or truncated ACDC download.** It must fail loudly before training, not train on partial data. Test: `test_fetch_acdc_rejects_bad_hash` (Task 6).
5. **Empty classes in ACDC volumes.** Some apical or basal slices have no RV. Per-class scoring must give NaN, not 0, when both prediction and ground truth are empty, as for Synapse organs. Test: `test_score_custom_classes_matches_manual` covers an empty class (Task 5).

---

### Task 1: Golden fingerprint of the v4 default model

**Files:**
- Create: `tests/test_ablation_flags.py`

**Interfaces:**
- Produces: `_fingerprint(model) -> dict` with keys `params:int`, `keys_hash:str` (sha256 of `"\n".join(f"{k}:{tuple(v.shape)}" for k, v in model.state_dict().items())`), `out_sum:float`, `out_abs:float`. Built from `torch.manual_seed(0); AsymPT(pretrained=False, use_deep_supervision=False).eval()` and `x = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(1))`, taking `model(x)['seg']`. Later tasks call it.

- [ ] **Step 1:** Write `_fingerprint` and run it once on the **unchanged** code to get the four golden values:
  `python -c "from tests.test_ablation_flags import _fingerprint, _v4; print(_fingerprint(_v4()))"`
- [ ] **Step 2:** Write `test_v4_default_fingerprint`. It asserts `params == 20_129_745`, `keys_hash ==` the golden hash, and `out_sum` / `out_abs` within `rel=1e-4` of the golden values (`pytest.approx`).
- [ ] **Step 3:** Run `python -m pytest tests/test_ablation_flags.py -q`. Expected: 1 passed.
- [ ] **Step 4:** Commit: `git add tests/test_ablation_flags.py && git commit -m "test: golden fingerprint of the v4 default model"`

### Task 2: Real 112² skip from the encoder stem (`skip_112_source`)

**Files:**
- Modify: `asympt/models/encoder.py` (`EfficientNetEncoder.forward`, key naming)
- Modify: `asympt/models/asympt.py` (`__init__` around line 155, `forward` around line 274)
- Test: `tests/test_ablation_flags.py`

**Interfaces:**
- Produces: `AsymPT(..., skip_112_source: str = 'f1_upsample')`, with allowed values `'f1_upsample' | 'stem'` (anything else raises `ValueError`). `self.skip_112_source` is stored.
- Produces: `EfficientNetEncoder.forward` names features by timm stage index, `f'f{idx}'` for `idx in out_indices`. The default `(1, 2, 3, 4)` still gives `f1..f4`. `(0, 1, 2, 3, 4)` adds `f0` (24 ch, 112² at 224 input). `get_output_channels()` follows the same naming.

- [ ] **Step 1:** Write the failing tests:
  - `test_stem_skip_uses_the_112_map`: `m = AsymPT(pretrained=False, use_deep_supervision=False, skip_112_source='stem')`. Assert `m.encoder.out_indices == (0, 1, 2, 3, 4)`. Assert `m.skip_112_proj` is a `Sequential` whose first layer is `nn.Conv2d(24, 32, kernel_size=1, bias=False)`, followed by BN and SiLU, with no `Upsample`. Assert the output `seg` shape is `(2, 9, 224, 224)` for a `(2, 3, 224, 224)` input.
  - `test_stem_skip_param_delta`: params(stem) − params(default) == `24*32 + 2*32 - (64*32*9 + 2*32)`, i.e. a 1×1 24→32 conv plus BN replaces a 3×3 64→32 conv plus BN.
  - `test_unknown_skip_source_raises`: `pytest.raises(ValueError)` for `'foo'`.
- [ ] **Step 2:** Run `python -m pytest tests/test_ablation_flags.py -q`. Expected: the 3 new tests FAIL (unexpected keyword).
- [ ] **Step 3:** Implement.
  - Pass `out_indices=(0, 1, 2, 3, 4)` to `EfficientNetEncoder` only when the source is `'stem'`.
  - Build the 1×1 projection in place of the upsample projection, in the same position in `__init__`, so the default path consumes RNG in the same order.
  - In `forward`, use `skip_112 = self.skip_112_proj(encoder_features['f0'])` for `'stem'`; the default stays `self.skip_112_proj(f1)`.
  - Leave `profile_table_iv` unchanged: it is only used for the default model.
- [ ] **Step 4:** Run `python -m pytest tests/test_ablation_flags.py -q`. Expected: all pass, **including `test_v4_default_fingerprint`**.
- [ ] **Step 5:** Commit: `feat(model): skip_112_source='stem' uses the encoder's 112² map`

### Task 3: No attention at 28², and ungated fusion (`attn_28`, `fusion`)

**Files:**
- Modify: `asympt/models/parallel_hybrid_block.py` (`GatedFusion.__init__/forward`, `ParallelHybridBlock.__init__/forward`)
- Modify: `asympt/models/asympt.py` (pass the flags into `ParallelHybridBlock`)
- Test: `tests/test_ablation_flags.py`

**Interfaces:**
- Produces: `GatedFusion(channels, gated: bool = True)`. With `gated=False`, no `self.gate` is built, and `forward` returns `self.fusion_conv(torch.cat([cnn_feat, trans_feat], 1))`.
- Produces: `ParallelHybridBlock(..., use_transformer: bool = True, gated: bool = True)`. With `use_transformer=False`, neither `trans_branch` nor `fusion` is built, and `forward` returns `(cnn_feat, cnn_feat, None)`.
- Produces: `AsymPT(..., attn_28: bool = True, fusion: str = 'gate')`, with `fusion` in `'gate' | 'concat'` (otherwise `ValueError`). `attn_28=False` with `fusion='concat'` raises `ValueError`, because there is nothing to fuse.

- [ ] **Step 1:** Write the failing tests:
  - `test_no_attn28_has_no_transformer_branch`: with `attn_28=False`, `not hasattr(m.hybrid_block, 'trans_branch')`, and params(default) − params(variant) == 414_920 + 49_696 (the transformer branch plus the fusion). The forward shape is OK.
  - `test_concat_fusion_drops_only_the_gate`: with `fusion='concat'`, params(default) − params(variant) == 16_672, and `m.hybrid_block.fusion` has no `gate` attribute. The forward shape is OK.
  - `test_bad_fusion_args_raise`: `fusion='sum'` raises, and `attn_28=False, fusion='concat'` raises.
- [ ] **Step 2:** Run the tests. Expected: the new ones FAIL.
- [ ] **Step 3:** Implement. Skip building the modules when they're off (don't build and then delete them), keeping the default construction order.
- [ ] **Step 4:** Run `python -m pytest tests/test_ablation_flags.py -q`. Expected: all pass, including the fingerprint.
- [ ] **Step 5:** Commit: `feat(model): attn_28 and fusion switches for the ablations`

### Task 4: Conv bottleneck and no GCV (`attn_14`, `use_gcv`); checkpoint round-trip; totals profiler

**Files:**
- Modify: `asympt/models/dual_swin_block.py` (add `ConvBottleneck`)
- Modify: `asympt/models/asympt.py` (flags, `forward` lines 268–282)
- Modify: `asympt/utils/eval3d.py:315` (`model_kwargs_from_checkpoint`)
- Modify: `asympt/utils/profiling.py` (add `profile_totals`)
- Test: `tests/test_ablation_flags.py`

**Interfaces:**
- Produces: `ConvBottleneck(dim: int, num_blocks: int = 4, output_gcv: bool = True)`. Each block is a residual `x + SiLU(BN(conv3×3(SiLU(BN(conv3×3(x))))))` with `bias=False`, and the block ends with a final SiLU after the residual add. `forward(x) -> (features, gcv | None)`, where the GCV is `AdaptiveAvgPool2d(1)` → `Linear(dim, dim)` → `LayerNorm` → `GELU`, the same head as `DualSwinBlock`.
- Produces: `AsymPT(..., attn_14: bool = True, use_gcv: bool = True)`.
  - `attn_14=False` builds `ConvBottleneck(bottleneck_channels, 4, output_gcv=use_gcv)` as `self.swin_bottleneck`. The attribute name is kept so profiling and checkpoints stay uniform.
  - `use_gcv=False` gives `DualSwinBlock(output_gcv=False)`, builds no `gcv_injector`, builds the decoder with `gcv_dim=None`, and in `forward` uses `bottleneck_enhanced = bottleneck_out` and passes `gcv=None` to the decoder.
- Produces: `ABLATION_KEYS = ('skip_112_source', 'attn_28', 'attn_14', 'fusion', 'use_gcv')` in `asympt/models/asympt.py`, exported from `asympt.models`. `model_kwargs_from_checkpoint` copies each of these keys that is present in `cfg` into the returned kwargs; absent keys are left out.
- Produces: `profile_totals(model, x) -> Dict[str, float]` with `params` and `flops`, using the existing `_flops` on the whole model. It works for every variant.

- [ ] **Step 1:** Write the failing tests:
  - `test_conv_bottleneck_matches_swin_size`: params(`ConvBottleneck(256, 4)`) is within ±5% of 4_814_000 (the `DualSwinBlock` count), and the output shapes are `(B, 256, 14, 14)` and `(B, 256)`.
  - `test_no_attn14_and_no_attn_variants_run`: `attn_14=False`, and `attn_28=False, attn_14=False`, both give `seg` of shape `(2, 9, 224, 224)`. For `attn_14=False`, `m.swin_bottleneck` is a `ConvBottleneck`. For A3, no `SwinTransformerBlock` exists anywhere in the model (`not any(isinstance(x, SwinTransformerBlock) for x in m.modules())`).
  - `test_no_gcv_removes_both_uses`: with `use_gcv=False`, `not hasattr(m, 'gcv_injector')`, `m.decoder.use_gcv is False`, `m.swin_bottleneck.output_gcv is False`, and params(default) − params(variant) == 131_584 + 132_096 + 66_304.
  - `test_old_checkpoint_config_loads_strict`: build the default model, save `{'config': {'img_size': 224, 'swin_num_blocks': 6}}` metadata, rebuild with `AsymPT(pretrained=False, **model_kwargs_from_checkpoint(meta))`, and `load_state_dict(strict=True)` raises nothing.
  - `test_variant_round_trips_through_checkpoint_config`: for each of `{'attn_14': False}`, `{'skip_112_source': 'stem'}` and `{'use_gcv': False}`, the kwargs from `model_kwargs_from_checkpoint({'config': flags})` include the flags, and strict loading of the original variant's state dict succeeds.
  - `test_profile_totals_matches_param_count`: `profile_totals(variant, x)['params'] == sum(p.numel() ...)` for A2.
  - The existing `tests/test_bugfixes.py::test_model_kwargs_from_checkpoint` must still pass unchanged (`mk({})` has exactly the 3 keys).
- [ ] **Step 2:** Run the tests. Expected: the new ones FAIL.
- [ ] **Step 3:** Implement as in Interfaces.
- [ ] **Step 4:** Run `python -m pytest -q`. Expected: 58 old tests + all new tests pass, including the fingerprint.
- [ ] **Step 5:** Commit: `feat(model): attn_14 / use_gcv ablation switches, checkpoint round-trip, profile_totals`

### Task 5: Per-class scoring for datasets other than Synapse

**Files:**
- Modify: `asympt/utils/eval3d.py` (`_case_metrics`, `_map_cases`, `score`, `summary_row`, `per_case_frame`)
- Test: `tests/test_eval3d.py`

**Interfaces:**
- Produces: `score(P, G, post=None, workers=1, classes: Sequence[int] = ORGANS)`. It reshapes to `(n_cases, len(classes), 2)`.
- Produces: `_case_metrics(pv, gv, classes=ORGANS)`. `_map_cases` passes `classes` through with `functools.partial`, so worker processes can still pickle it.
- Produces: `summary_row(res, *, names=ORGAN_NAMES, **labels)` and `per_case_frame(res, names=ORGAN_NAMES)`.
- Produces: `ACDC_CLASSES = (1, 2, 3)` and `ACDC_NAMES = ('RV', 'Myo', 'LV')` in `eval3d`.

- [ ] **Step 1:** Write the failing tests:
  - `test_score_custom_classes_matches_manual`: two synthetic `(4, 16, 16)` cases with labels 0–3. In case B, class 1 is absent from both the prediction and the ground truth. Check that `score(..., classes=(1, 2, 3))` gives `per_case_dice.shape == (2, 3)`, NaN for case B class 1, and that `dice` equals the manual nanmean of medpy `dc × 100`.
  - `test_score_default_unchanged`: the existing tests in `tests/test_eval3d.py` pass as they are (no edits).
  - `test_summary_row_custom_names`: with `names=ACDC_NAMES` the row has keys `RV_Dice`, `Myo_Dice`, `LV_Dice`, and no `Aorta_Dice`.
  - `test_parallel_custom_classes_matches_serial`: `workers=2` equals `workers=1` for the classes `(1, 2, 3)`.
- [ ] **Step 2:** Run `python -m pytest tests/test_eval3d.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `python -m pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit: `feat(eval): score / summary_row / per_case_frame take the class list (ACDC)`

### Task 6: ACDC dataset and verified download

**Files:**
- Create: `asympt/datasets/acdc.py`
- Modify: `asympt/datasets/slice_dataset.py` (`SynapseSliceDataset.__init__` gains `files: Sequence[str] = None`; when it's given, the directory listing is skipped)
- Test: `tests/test_acdc.py`

**Interfaces:**
- Produces: `ACDC_ZIP_URL = 'https://zenodo.org/records/15038913/files/ACDC.zip?download=1'`, `ACDC_MD5`, `ACDC_SHA256` (the values in Global Constraints).
- Produces: `fetch_acdc(dest_dir) -> Path`. It downloads with `urllib`, checks **both** hashes (raising `RuntimeError` on a mismatch and deleting the partial file), extracts, and returns `<dest>/ACDC`. If an extracted folder whose lists match the expected counts (1304 / 182 / 40) already exists, it is reused.
- Produces: `ACDCSliceDataset(root, split, img_size=224, augment=False, **aug_kwargs)`, where `split` is `'train' | 'valid' | 'test'`.
  - Subclass of `SynapseSliceDataset`. Files come from `root/lists_ACDC/{split}.txt` → `root/{split}/<item>`.
  - `_load_and_process` reads key `img` (not `image`). Case ID: `case_XXX_ED` / `case_XXX_ES`.
  - A slice file `case_XXX_slice{PH}_{k}.npz` gives slice index `k`. A volume file `case_XXX_volume_{PH}.npz` gives one item per z.
  - It uses the base `_prep` unchanged: per-slice z-score, no resize at 224.
  - The class count is not stored on the dataset; the notebook passes `num_classes=4`.

- [ ] **Step 1:** Write the failing tests. Use a `tmp_path` fixture that writes a fake `ACDC/` with `lists_ACDC`, two training cases with 3 slices per phase, one test volume `(3, 224, 224)` with key `img`, and uint8 labels.
  - `test_acdc_case_ids_and_slices`: training cases are `{'case_001_ED', 'case_001_ES', 'case_004_ED', 'case_004_ES'}` with slices `{0, 1, 2}`. The test dataset has 3 items with case `case_002_ED`.
  - `test_acdc_adj3_neighbours_stay_in_volume`: for every index, the `Adj3` prev/next neighbour maps point to an index with the same case ID.
  - `test_acdc_reads_img_key_and_zscores`: each cached slice has mean ≈ 0 and std ≈ 1 (atol 1e-4), and the labels are unchanged.
  - `test_fetch_acdc_rejects_bad_hash`: monkeypatch the download to write junk bytes. `fetch_acdc` raises `RuntimeError` and leaves no zip behind.
- [ ] **Step 2:** Run `python -m pytest tests/test_acdc.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement as in Interfaces. Leave Synapse behaviour untouched: `files=None` keeps the current listing.
- [ ] **Step 4:** Run `python -m pytest -q`. Expected: all pass. Then a real-data check on the zip already downloaded to the scratchpad:
  `python -c "from asympt.datasets.acdc import ACDCSliceDataset as D; r='<scratch>/ACDC'; print([len(D(r,s,show_progress=False)) for s in ('train','valid','test')])"`
  Expected: `[1304, 182, N]`, where N is the number of test slices (about 380).
- [ ] **Step 5:** Commit: `feat(data): ACDC dataset (MT-UNet preprocessed, Zenodo 15038913) with hash-checked download`

### Task 7: `AsymPT_Ablation_ACDC.ipynb`

**Files:**
- Create: `AsymPT_Ablation_ACDC.ipynb` (cells mirror `AsymPT_Orientation_Resolution.ipynb`; copy cells 1–4 and 9 and adapt them)
- Create: `outputs/ablation_acdc/.gitkeep`

**Interfaces:**
- Consumes: `AsymPT(**flags)` and `ABLATION_KEYS` (Tasks 2–4), `profile_totals` (Task 4), `score(..., classes)` / `summary_row(names=)` / `per_case_frame(names=)` / `ACDC_CLASSES` / `ACDC_NAMES` (Task 5), and `fetch_acdc` / `ACDCSliceDataset` (Task 6).
- Produces: per stage, `<tag>_log.csv` and `<tag>_last.pth`; `skip_choice.json`; `ablation_results.csv`; `ablation_per_organ.csv`; `per_case_<key>_native.csv` and `per_case_<key>_model_grid.csv`; `ablation_effects.csv`; `ablation_profile.csv`; `acdc_results.csv`; `per_case_acdc.csv`.

Notebook sections:
1. **Environment.** As in the orientation notebook. `ASYMPT_COMMIT` is the pushed commit from Task 8. Also `!pip install ... ` as before.
2. **Configuration.** The v4 constants from Global Constraints, verbatim.
   - `VARIANTS = {'H1': ('dev3s_skip', {'skip_112_source': 'stem'}, 'dev'), 'A1': ('abl_no_attn28', {'attn_28': False}, 'all'), 'A2': ('abl_no_attn14', {'attn_14': False}, 'all'), 'A3': ('abl_no_attn', {'attn_28': False, 'attn_14': False}, 'all'), 'A4': ('abl_no_gate', {'fusion': 'concat'}, 'all'), 'A5': ('abl_no_gcv', {'use_gcv': False}, 'all'), 'A6': ('abl_skip_stem', {'skip_112_source': 'stem'}, 'all')}`.
   - `V4 = dict(folder='Orientation_resolution_150ep', dev3s_heldout_mean=85.26, headline_native=82.31)`.
   - `PROMOTE_MARGIN = 0.5`, `PROMOTE_EPOCHS = (135, 140, 145, 150)`.
   - `RUN_ONLY = None`: a list of stage IDs, so a Colab account can run one stage while Kaggle runs others.
   - `SMOKE = False`. When `True`, it sets `epochs=2` and `max_steps_per_epoch=2`, gives every tag a `_smoke` suffix, uses the decision file `skip_choice_smoke.json` (written whatever the held-out number), and sends **all** outputs to `RUN_DIR / 'smoke'`. Scoring still runs, to exercise the code, but nothing goes to the real CSV paths: the scoring cell asserts `SMOKE or out_dir == RUN_DIR`.
3. **Data.** Synapse split asserts as in cell 8 (held-out `case0033/0031/0010`; 18 volumes).
4. **Stages.** Loop over `VARIANTS` in the order H1, A6, A1, A2, A3, A4, A5.
   - Each stage calls `run_stage(tag, flags, idx, held)`. `new_model` passes `**flags`, and `extra_meta` records `**flags` so `eval_model` rebuilds the variant.
5. **Headline decision.** Frozen like cell 14, but against `V4['dev3s_heldout_mean']`. It writes `skip_choice.json` with `{'skip_heldout_mean', 'v4_heldout_mean', 'gain', 'margin', 'epochs_averaged', 'promoted', 'heldout_cases'}`.
6. **ACDC stage C1.** Runs only once `skip_choice.json` exists.
   - `fetch_acdc('/kaggle/working/acdc_data' if IS_KAGGLE else './data/acdc')` (on Colab, `/content/acdc_data`). The train set is `ACDCSliceDataset(root, 'train', augment=True, **AUG['upright'])`, and the validation set is logged only.
   - The model is `AsymPT(num_classes=4, **({'skip_112_source': 'stem'} if promoted else {}))`, with loss `CombinedLoss(num_classes=4, ...)` and `soft_class_weights(..., 4)`. The tag is `acdc`.
7. **Test scoring.** Runs only when all stages are complete.
   - Re-score v4 from Drive `V4['folder']` and assert native Dice `== 82.31`.
   - Score A1–A6 with the native and 224² grids.
   - Write `ablation_effects.csv`: per variant, the paired per-case native Dice difference vs v4, with mean, `Paired SE = std(ddof=1) / sqrt(12)` and `n_better / 12`.
   - Write `ablation_profile.csv` from `profile_totals` (params and GFLOPs at 224).
   - Score ACDC with `classes=ACDC_CLASSES` and `names=ACDC_NAMES` on the 40 test volumes.
   - Print the LaTeX rows.
8. **Status.** As in cell 23.

- [ ] **Step 1:** Build the notebook with `nbformat`, using a script in the scratchpad (not committed). No outputs, and the kernel metadata copied from the orientation notebook.
- [ ] **Step 2:** Verify it parses and every code cell compiles:
  `python -c "import nbformat,ast; nb=nbformat.read('AsymPT_Ablation_ACDC.ipynb',4); nbformat.validate(nb); [ast.parse('\n'.join(l for l in c.source.splitlines() if not l.lstrip().startswith('!'))) for c in nb.cells if c.cell_type=='code']; print('ok')"`
  Expected: `ok`.
- [ ] **Step 3:** Grep for leaks: `grep -n -E "ghp_|[A-Za-z0-9_-]{28,}|authuser|acc[0-9]" AsymPT_Ablation_ACDC.ipynb`. Expected: no secrets, IDs or account labels; only the commit hash and the Zenodo hash.
- [ ] **Step 4:** Commit: `feat(notebook): AsymPT_Ablation_ACDC.ipynb for the ablations, real skip and ACDC`

### Task 8: Push, pin, smoke run, hand-off

- [x] **Step 1:** Ask the user before pushing; the repo is public. On approval, run `git push origin main` and set `ASYMPT_COMMIT` in the notebook to the pushed package commit. Commit that as `chore(notebook): pin asympt commit`, then push.
- [x] **Step 2:** The user runs the notebook on Kaggle (T4) with `SMOKE = True`. Expected: every stage, including C1, finishes 2 epochs, and scoring runs end to end into `smoke/`. v4 is scored on all 12 test volumes and the v4 re-score assert (82.31) passes. To save billed GPU time, each ablation (A1–A6) is predicted and scored on only 2 test volumes and ACDC on 2 test volumes, so the n = 12 and 40-volume asserts are skipped in SMOKE only; every rebuild, predict, score and CSV path still runs. Afterwards, the user deletes the `smoke` subfolder from the Drive folder.
- [x] **Step 3:** The user sets `SMOKE = False` and starts the real runs: Kaggle runs H1 and A6 first, and Colab accounts take stages through `RUN_ONLY`. Update memory with the stage-to-session map as runs finish.

**Run status (2026-11-27).** Steps 1–2 are done: `ASYMPT_COMMIT` is pinned to 4331596 and the SMOKE run passed end to end (v4 re-score 82.31 native / 83.06 at 224). Step 3 is in progress; the run log is in the spec, under "Run log".
