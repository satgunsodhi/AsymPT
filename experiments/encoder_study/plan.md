# v5 (ConvNeXt encoder, gallbladder sampling) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a ConvNeXt-Tiny encoder option and gallbladder-weighted sampling to the `asympt` package, and a Kaggle notebook `AsymPT_v5.ipynb` that runs D1 → D2 → final18_v5 under the +0.5 held-out rule and scores the result once.

**Architecture:** `AsymPT(encoder_name=...)` swaps the backbone; encoder features are named by stride (`f1`=56², `f2`=28², `f3`=14², `f4`=7²) so every later layer is unchanged. A sampler helper in `slice_dataset.py` draws gallbladder slices 3× as often, resume-stable through the loader's generator. The notebook is a copy of `AsymPT_Ablation_ACDC.ipynb`'s machinery (Drive resume, `advance`, `train_stage`, CPU scoring) with three stages and two frozen decision files.

**Tech Stack:** PyTorch, timm 1.0.x (`convnext_tiny.fb_in22k_ft_in1k`), pytest, Jupyter (Kaggle T4).

**Spec:** `design.md`

## Global Constraints

- No test-time augmentation anywhere (AGENTS.md). Every score is single-pass `model(x)`.
- v4 stays bit-identical: `tests/test_ablation_flags.py::test_v4_default_fingerprint` passes unchanged (golden values never re-captured).
- v4 recipe unchanged for every stage: `RT`, `LOSS`, `DS_WEIGHTS`, `AUG['upright']`, batch 12, seed 42, 150 epochs, last-epoch EMA, `encoder_lr_scale=0.1`.
- Promotion rule: mean held-out Dice over epochs (135, 140, 145, 150) must beat the reference by ≥ 0.5. D1 reference = 85.26 (v4 `dev3s_upright`). D2 reference = D1's mean if D1 promoted, else 85.26.
- Gallbladder = label 2; sampling factor = 3.0, fixed, not tuned.
- Decisions are written once to `v5_choice.json` (SMOKE: `v5_choice_smoke.json`) and never recomputed; no test score exists when they are made.
- Test scoring on CPU (`SCORE_DEVICE`), v4 re-score must reproduce 82.31 native before anything else is scored.
- Stage IDs / tags: D1 `dev3s_convnext`, D2 `dev3s_gbsample`, F5 `final18_v5`. Drive folder `V5_150ep`. Output dir `outputs/v5`.
- Notebook text is neutral and factual.

## Review Focus

1. A stage resumed mid-run with the gallbladder sampler draws the same batches as an uninterrupted run — Task 2 pins it.
2. The sampler's weights are per position of the `Adj3` subset, not per base index, and held-out slices never enter it — Task 2 pins it.
3. A checkpoint written before this change (no `encoder_name` in its config) rebuilds as EfficientNet-B3 and loads strictly — Task 1 pins it.
4. `skip_112_source='stem'` with ConvNeXt (no 112² map) fails loudly at construction — Task 1 pins it.
5. D2 or F5 started in a session where the previous decision file does not exist yet waits instead of training on a guessed base — Task 3 pins it in the SMOKE harness.

---

### Task 1: ConvNeXt encoder option

**Files:**
- Modify: `asympt/models/encoder.py` (`EfficientNetEncoder`: take `model_name`, name features by stride)
- Modify: `asympt/models/asympt.py` (`AsymPT.__init__` param `encoder_name`; `ABLATION_KEYS`)
- Modify: `asympt/utils/eval3d.py:337-356` only if `model_kwargs_from_checkpoint` needs it (it copies `ABLATION_KEYS`, so likely no change)
- Test: `tests/test_ablation_flags.py`

**Interfaces:**
- Produces: `ENCODERS = {'efficientnet_b3': 'efficientnet_b3', 'convnext_tiny': 'convnext_tiny.fb_in22k_ft_in1k'}` in `asympt/models/encoder.py`; `EfficientNetEncoder(pretrained, freeze_stages=0, out_indices=None, model_name='efficientnet_b3')` whose `forward` returns `{'f{k}': ...}` with `k = log2(stride) - 1`; `AsymPT(..., encoder_name: str = 'efficientnet_b3')`; `ABLATION_KEYS == ('skip_112_source', 'attn_28', 'attn_14', 'fusion', 'use_gcv', 'encoder_name')`.
- `out_indices=None` means "the stages at strides 4, 8, 16, 32" (EfficientNet: `(1, 2, 3, 4)`, ConvNeXt: `(0, 1, 2, 3)`); `skip_112_source='stem'` additionally requests stride 2 and raises `ValueError` if the backbone has none.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_ablation_flags.py`; update `test_ablation_keys_exported` and the key set in `test_old_checkpoint_config_loads_strict` to include `'encoder_name'`)

```python
def test_convnext_features_named_by_stride():
    m = AsymPT(pretrained=False, use_deep_supervision=False, encoder_name='convnext_tiny').eval()
    assert m.encoder.get_output_channels() == {'f1': 96, 'f2': 192, 'f3': 384, 'f4': 768}
    with torch.no_grad():
        out = m(torch.randn(1, 3, 224, 224))['seg']
    assert out.shape == (1, 9, 224, 224)

def test_convnext_has_no_stem_skip():
    with pytest.raises(ValueError, match='stride-2'):
        AsymPT(pretrained=False, encoder_name='convnext_tiny', skip_112_source='stem')

def test_unknown_encoder_raises():
    with pytest.raises(ValueError, match='encoder_name'):
        AsymPT(pretrained=False, encoder_name='resnet50')

def test_convnext_param_count():
    m = AsymPT(pretrained=False, use_deep_supervision=False, encoder_name='convnext_tiny')
    n = _n_params(m)
    assert 35_000_000 < n < 42_000_000   # ~20.13M - EfficientNet-B3 features + ConvNeXt-T 27.8M
```

Add `{'encoder_name': 'convnext_tiny'}` to the `test_variant_round_trips_through_checkpoint_config` parametrize list. `test_v4_default_fingerprint` stays untouched.

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest tests/test_ablation_flags.py -q`
Expected: the new tests and the two updated key tests FAIL (`unexpected keyword argument 'encoder_name'`); `test_v4_default_fingerprint` PASSES.

- [ ] **Step 3: Implement** the interfaces above. Name each timm feature by `self.backbone.feature_info.reduction()`; never by list position. Record the chosen exact print of `n` in the commit message (not in the test).

- [ ] **Step 4: Run the full suite**

Run: `python -m pytest -q`
Expected: all pass (92 before this task, plus the new ones); `test_v4_default_fingerprint` unchanged and passing.

- [ ] **Step 5: Commit**

```bash
git add asympt/models/encoder.py asympt/models/asympt.py tests/test_ablation_flags.py
git commit -m "feat(model): encoder_name option (ConvNeXt-Tiny in22k); encoder features named by stride"
```

### Task 2: Gallbladder-weighted, resume-stable sampler

**Files:**
- Modify: `asympt/datasets/slice_dataset.py` (new helper next to `case_to_indices`)
- Modify: `asympt/datasets/__init__.py` (export)
- Test: `tests/test_slice_dataset.py`, `tests/test_train_scratch.py`

**Interfaces:**
- Produces: `organ_weighted_sampler(labels: Sequence[torch.Tensor], idxs: Sequence[int], organ: int = 2, factor: float = 3.0, generator: torch.Generator = None) -> torch.utils.data.WeightedRandomSampler` with `num_samples=len(idxs)`, `replacement=True`, `weights[j] = factor if (labels[idxs[j]] == organ).any() else 1.0` (indexed by position `j` in the subset, matching `Adj3(base, idxs)`).
- Loader contract (used by Task 3): `DataLoader(ds, batch_size=12, sampler=s, num_workers=..., drop_last=True, worker_init_fn=seed_worker, generator=g)` with **the same `g` object** passed to the sampler, so `train_scratch`'s `gen.manual_seed(seed + epoch)` reseeds both.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_slice_dataset.py
def test_organ_sampler_weights_follow_subset_positions():
    labels = [torch.zeros(4, 4, dtype=torch.long) for _ in range(6)]
    labels[1][0, 0] = 2; labels[4][1, 1] = 2
    s = organ_weighted_sampler(labels, idxs=[4, 0, 1], organ=2, factor=3.0)
    assert s.weights.tolist() == [3.0, 1.0, 3.0]
    assert s.num_samples == 3 and s.replacement

def test_organ_sampler_raises_draw_rate():
    labels = [torch.full((2, 2), 2 if i < 10 else 0) for i in range(100)]
    g = torch.Generator().manual_seed(0)
    s = organ_weighted_sampler(labels, list(range(100)), factor=3.0, generator=g)
    draws = torch.tensor([i for _ in range(10) for i in iter(s)])   # 10 epochs of 100 draws
    frac = (draws < 10).float().mean().item()
    assert 0.15 < frac < 0.40          # expected 30/120 = 0.25

def test_organ_sampler_reseed_repeats_order():
    labels = [torch.full((2, 2), i % 3) for i in range(30)]
    g = torch.Generator()
    s = organ_weighted_sampler(labels, list(range(30)), generator=g)
    g.manual_seed(7); a = list(iter(s))
    g.manual_seed(7); b = list(iter(s))
    assert a == b
```

```python
# tests/test_train_scratch.py — same shape as test_pause_resume_matches_uninterrupted,
# but the train loader uses organ_weighted_sampler with the loader's generator.
def test_pause_resume_matches_uninterrupted_with_sampler(tmp_path): ...
```

The last test reuses the file's existing fixtures/helpers for the tiny model and the pause; it asserts the final weights of the paused-and-resumed run equal the uninterrupted run's, exactly as the existing test does.

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest tests/test_slice_dataset.py tests/test_train_scratch.py -q`
Expected: FAIL with `ImportError: cannot import name 'organ_weighted_sampler'`.

- [ ] **Step 3: Implement `organ_weighted_sampler`** per the interface (weights as `torch.double`). If the resume test fails because `train_scratch` reseeds only `train_loader.generator`, do not change `train_scratch`; pass the same generator to the sampler (the contract above).

- [ ] **Step 4: Run the full suite**

Run: `python -m pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add asympt/datasets/slice_dataset.py asympt/datasets/__init__.py tests/test_slice_dataset.py tests/test_train_scratch.py
git commit -m "feat(data): organ_weighted_sampler (gallbladder 3x), resume-stable through the loader generator"
```

### Task 3: `AsymPT_v5.ipynb`

**Files:**
- Create: `AsymPT_v5.ipynb` (start from a copy of `AsymPT_Ablation_ACDC.ipynb`; keep cells 1–4 and the helper cell 9 machinery; drop H1/A*/C1/ACDC)

**Interfaces:**
- Consumes: Task 1 `AsymPT(encoder_name=...)`, `ABLATION_KEYS`; Task 2 `organ_weighted_sampler` and the loader contract.
- Produces (stage table, configuration cell):

| ID | Tag | Data | Flags | Sampler | Waits for |
|---|---|---|---|---|---|
| D1 | `dev3s_convnext` | 15 dev vols, held-out case0033/0031/0010 | `{'encoder_name': 'convnext_tiny'}` | none | — |
| D2 | `dev3s_gbsample` | same | D1 winner's flags | gallbladder ×3 | `v5_choice.json['d1']` |
| F5 | `final18_v5` | all 18 | winner flags | if D2 promoted | `v5_choice.json['d2']`, and at least one step promoted |

- `v5_choice.json`: `{'d1': {'heldout_mean', 'reference': 85.26, 'gain', 'promoted', 'epochs'}, 'd2': {... 'reference': <d1 mean or 85.26>}}`. Each key is written once, the first time its stage is complete, and uploaded to Drive; later sessions read it.
- If neither step is promoted, F5 is reported as `no v5: v4 stays the headline` and nothing is trained or scored beyond the v4 re-score.
- `train_stage` gets a `gb_factor: Optional[float]` argument: when set, the loader is built per the Task 2 contract; `extra_meta` records `encoder_name` (via `V4_FLAGS` + flags, as today) and `gb_factor`.
- Scoring (only when F5 is complete): v4 re-score must equal 82.31 native; then F5 native 512² and 224², per-organ table, paired per-case native difference vs v4, `profile_totals` row for F5, LaTeX row. Files: `v5_results_native.csv`, `v5_results_224.csv`, `v5_per_case_native.csv`, `v5_profile.csv`.
- Markdown: what each stage measures and the rule, in the neutral style of the ablation notebook's cell 0.

- [ ] **Step 1: Build the notebook** from the table above. Keep `RUN_ONLY`, `SMOKE`, `SESSION_HOURS`, the deadline gate, `SCORE_BUDGET_H`, the CPU-only-session behaviour and the recovery notes. `ASYMPT_COMMIT = None` until Task 4.

- [ ] **Step 2: Static checks**

Run: `python -m pyflakes <(jupyter nbconvert --to script --stdout AsymPT_v5.ipynb)` (or the equivalent used for Task 7 of the ablation plan)
Expected: no undefined names.

- [ ] **Step 3: Local SMOKE with fake data** (the harness used for the ablation notebook's Task 7: tiny fake `train_npz`/`test_vol_h5`, no Drive, CPU). Run four sessions in a row and check:
  1. session 1 with `RUN_ONLY=['D2']` before D1 exists: D2 reports `waits for the D1 decision` and trains nothing (Review Focus 5);
  2. `RUN_ONLY=None`: D1 trains, `v5_choice.json['d1']` written; D2 trains with the sampler; `['d2']` written;
  3. force both `promoted` true in a copy of the choice file: F5 trains and scoring runs end to end;
  4. force both false: F5 reports `no v5` and nothing else is scored.
Expected: all four behave as listed; `git status` shows only `AsymPT_v5.ipynb` (fake data and outputs outside the repo).

- [ ] **Step 4: Commit**

```bash
git add AsymPT_v5.ipynb
git commit -m "feat(notebook): AsymPT_v5.ipynb (D1 ConvNeXt encoder, D2 gallbladder sampling, final18_v5) under the held-out rule"
```

### Task 4: Push, pin, Kaggle SMOKE (needs the user's OK to push)

- [ ] **Step 1:** Ask the user; push `main`.
- [ ] **Step 2:** Set `ASYMPT_COMMIT` to the full 40-char SHA of the Task 2/3 package commit; commit `chore(notebook): pin asympt commit <sha>`; push.
- [ ] **Step 3:** The user creates a second Kaggle kernel from `AsymPT_v5.ipynb` in the UI (secrets attached, T4, internet on, Synapse dataset), runs with `SMOKE=True`, then `SMOKE=False`, `RUN_ONLY=None`. Never start it from the CLI.
- [ ] **Step 4:** Check with `kaggle kernels status <slug>` and logs only (`--file-pattern '\.(csv|json|log|txt)$'`). SMOKE passes if v4 re-scores 82.31 / 83.06 and every stage path ran.

## Out of scope (later plan, only if F5 exists)

Rerunning A1–A6 and C1 on v5: parameterise `AsymPT_Ablation_ACDC.ipynb` by a `BASE` (flags + sampler) with a new Drive folder, after the v5 decision.
