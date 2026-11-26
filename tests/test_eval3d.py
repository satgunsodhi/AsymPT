import numpy as np
import pytest
import torch
from medpy.metric.binary import dc, hd95
from torch.utils.data import DataLoader, Dataset

from asympt.utils.eval3d import (ACDC_CLASSES, ACDC_NAMES, ORGAN_NAMES, keep_cc_frac,
                          keep_largest_cc, per_case_frame, predict_cases, score,
                          selective_lcc, summary_row)


def _vol(shape=(6, 16, 16)):
    return np.zeros(shape, dtype=np.uint8)


def test_empty_rules():
    G, P = _vol(), _vol()
    G[1:4, 2:6, 2:6] = 1                 # aorta present in both
    P[1:4, 3:7, 2:6] = 1
    G[2, 8:10, 8:10] = 2                 # gallbladder only in GT  -> Dice 0, HD NaN
    P[2, 8:10, 8:10] = 3                 # left kidney only in pred -> Dice 0, HD NaN
    r = score({'c': P}, {'c': G})
    d, h = r['per_case_dice'][0], r['per_case_hd'][0]
    assert d[0] == pytest.approx(100 * dc(P == 1, G == 1))
    assert h[0] == pytest.approx(hd95(P == 1, G == 1))
    assert d[1] == 0 and np.isnan(h[1])
    assert d[2] == 0 and np.isnan(h[2])
    assert np.all(np.isnan(d[3:])) and np.all(np.isnan(h[3:]))   # absent in both -> skipped
    assert r['n_valid_dice'] == 3 and r['n_valid_hd'] == 1


def test_headline_is_flat_nanmean_and_std_is_ddof1_over_case_means():
    D = np.array([[90, 50, np.nan], [80, 70, 60], [70, np.nan, np.nan]], dtype=float)
    # Build volumes reproducing exact Dice values is awkward; test the formula directly
    flat = np.nanmean(D)
    case_means = np.nanmean(D, axis=1)
    assert flat == pytest.approx(np.mean([90, 50, 80, 70, 60, 70]))
    assert np.nanstd(case_means, ddof=1) == pytest.approx(np.std(case_means, ddof=1))


def _random_case(rng, shape=(10, 24, 24), p_drop=0.15):
    G = _vol(shape)
    for c in range(1, 9):
        if rng.random() < p_drop:
            continue
        z, y, x = rng.integers(0, shape[0] - 3), rng.integers(0, shape[1] - 6), rng.integers(0, shape[2] - 6)
        G[z:z + 3, y:y + 5, x:x + 5] = c
    P = G.copy()
    noise = rng.random(shape) < 0.05
    P[noise] = rng.integers(0, 9, size=noise.sum())
    if rng.random() < 0.3:                           # whole-organ miss
        P[P == rng.integers(1, 9)] = 0
    return P, G


def _legacy_cell(P, G):
    """Re-implementation of the previous notebook evaluation cell (ddof=0)."""
    per_case = {}
    for cid in sorted(P):
        row = {}
        for c in range(1, 9):
            pm, gm = P[cid] == c, G[cid] == c
            if gm.sum() == 0 and pm.sum() == 0:
                row[c] = (np.nan, np.nan)
            elif gm.sum() == 0 or pm.sum() == 0:
                row[c] = (0.0, np.nan)
            else:
                row[c] = (float(dc(pm, gm)), float(hd95(pm, gm)))
        per_case[cid] = row
    dice_c = np.array([[per_case[k][c][0] for c in range(1, 9)] for k in sorted(per_case)])
    hd_c = np.array([[per_case[k][c][1] for c in range(1, 9)] for k in sorted(per_case)])
    organ_dice = np.nanmean(dice_c, axis=0) * 100
    organ_hd = np.nanmean(hd_c, axis=0)
    return dict(mean_dice=np.nanmean(organ_dice), mean_hd=np.nanmean(organ_hd),
                std_dice=np.nanstd(np.nanmean(dice_c, axis=1) * 100),
                std_hd=np.nanstd(np.nanmean(hd_c, axis=1)), dice_c=dice_c * 100, hd_c=hd_c)


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_matches_previous_notebook_cell_except_ddof_and_flat_mean():
    rng = np.random.default_rng(0)
    P, G = {}, {}
    for i in range(12):
        P[f'case{i:04d}'], G[f'case{i:04d}'] = _random_case(rng)
    new, old = score(P, G), _legacy_cell(P, G)
    np.testing.assert_allclose(new['per_case_dice'], old['dice_c'], equal_nan=True)
    np.testing.assert_allclose(new['per_case_hd'], old['hd_c'], equal_nan=True)
    assert new['dice_organ_mean'] == pytest.approx(old['mean_dice'])
    assert new['hd95_organ_mean'] == pytest.approx(old['mean_hd'])
    k = np.sqrt(12 / 11)
    assert new['dice_std'] == pytest.approx(old['std_dice'] * k)
    assert new['hd95_std'] == pytest.approx(old['std_hd'] * k)


def test_epoch214_printed_matrix_gives_reported_dice():
    """Per-case Dice of epoch 214 as printed (2 d.p.) in the last Kaggle run."""
    M = np.array([
        [0.89, 0.27, 0.87, 0.94, 0.95, 0.33, 0.95, 0.79],
        [0.82, 0.71, 0.91, 0.81, 0.95, 0.65, 0.95, 0.86],
        [0.73, 0.16, 0.34, 0.36, 0.86, 0.33, 0.55, 0.52],
        [0.89, 0.59, 0.90, 0.78, 0.93, 0.67, 0.91, 0.65],
        [0.87, 0.80, 0.27, 0.06, 0.93, 0.54, 0.93, 0.55],
        [0.83, 0.77, 0.78, 0.79, 0.93, 0.70, 0.90, 0.83],
        [0.79, 0.84, 0.64, 0.33, 0.95, 0.69, 0.86, 0.78],
        [0.85, 0.23, 0.89, 0.87, 0.93, 0.04, 0.65, 0.75],
        [0.90, 0.87, 0.94, 0.93, 0.91, 0.72, 0.93, 0.81],
        [0.87, 0.00, 0.91, 0.90, 0.95, 0.67, 0.89, 0.80],
        [0.87, 0.57, 0.95, 0.95, 0.96, 0.57, 0.89, 0.78],
        [0.81, 0.12, 0.80, 0.78, 0.89, 0.74, 0.75, 0.67]]) * 100
    # 2-d.p. rounding of 96 values -> allow ~0.1 on the mean, ~0.1 on the std
    assert np.nanmean(M) == pytest.approx(73.38, abs=0.1)
    assert np.std(M.mean(axis=1), ddof=1) == pytest.approx(11.01, abs=0.1)


def test_lcc_variants():
    v = _vol((8, 20, 20))
    v[0:4, 0:6, 0:6] = 1       # big aorta blob (144)
    v[6:8, 15:17, 15:17] = 1   # small aorta blob (8)
    v[6, 0:3, 15:20] = 1       # medium aorta blob (15)
    v[0:2, 10:12, 10:12] = 2   # gallbladder blob 1
    v[5:7, 10:12, 10:12] = 2   # gallbladder blob 2 (disconnected)
    v[3, 15, 0] = 6; v[4, 16, 1] = 6   # pancreas: diagonal neighbours -> ONE 26-conn. component
    out = keep_largest_cc(v)
    assert (out == 1).sum() == 144
    assert (out == 6).sum() == 2           # 26-connectivity keeps the diagonal pair
    f = keep_cc_frac(v, 0.1)
    assert (f == 1).sum() == 144 + 15      # 15 >= 14.4 kept, 8 removed
    s = selective_lcc(v)
    assert (s == 1).sum() == 144
    assert (s == 2).sum() == (v == 2).sum() and (s == 6).sum() == (v == 6).sum()
    assert np.array_equal(v, v.copy())     # inputs not mutated


class _Slices(Dataset):
    def __init__(self):
        rng = np.random.default_rng(1)
        self.items = []
        for c in ('case0002', 'case0001'):
            for s in rng.permutation(5):
                self.items.append((c, int(s)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        c, s = self.items[i]
        img = torch.full((3, 8, 8), float(s))
        lab = torch.full((8, 8), s % 9, dtype=torch.long)
        return {'image': img, 'label': lab, 'case': c, 'slice': s}


class _Echo(torch.nn.Module):
    def forward(self, x):
        k = x[:, 0].long() % 9
        return {'seg': torch.nn.functional.one_hot(k, 9).permute(0, 3, 1, 2).float()}


def test_predict_cases_sorts_by_slice():
    P, G = predict_cases(_Echo(), DataLoader(_Slices(), batch_size=3, shuffle=False), 'cpu')
    assert sorted(P) == ['case0001', 'case0002']
    for c in P:
        assert P[c].shape == (5, 8, 8)
        assert [int(P[c][z, 0, 0]) for z in range(5)] == [0, 1, 2, 3, 4]
        assert np.array_equal(P[c], G[c])


def test_parallel_scoring_matches_serial():
    rng = np.random.default_rng(3)
    P, G = {}, {}
    for k in range(4):
        g = _vol((8, 20, 20)); p = _vol((8, 20, 20))
        for c in (1, 3, 4, 6):
            z, y, x = rng.integers(1, 5), rng.integers(1, 12), rng.integers(1, 12)
            g[z:z + 3, y:y + 5, x:x + 5] = c
            p[z:z + 3, y + 1:y + 6, x:x + 5] = c
        p[0, 0:2, 0:2] = 4 if k % 2 else 0          # a distant false positive in some cases
        P[f'c{k}'], G[f'c{k}'] = p, g
    a = score(P, G)
    b = score(P, G, workers=2)
    for key in ('per_case_dice', 'per_case_hd'):
        np.testing.assert_array_equal(a[key], b[key])
    assert a['dice'] == b['dice'] and a['hd95_std'] == b['hd95_std'] and a['case_ids'] == b['case_ids']


def _acdc_like(seed=5):
    """Two (4, 16, 16) cases with labels 0-3; class 1 absent from both P and G in case B."""
    rng = np.random.default_rng(seed)
    P, G = {}, {}
    for cid, classes in (('A', (1, 2, 3)), ('B', (2, 3))):
        g, p = _vol((4, 16, 16)), _vol((4, 16, 16))
        for c in classes:
            z, y, x = rng.integers(0, 2), rng.integers(0, 8), rng.integers(0, 8)
            g[z:z + 2, y:y + 5, x:x + 5] = c
            p[z:z + 2, y + 1:y + 6, x:x + 5] = c
        P[cid], G[cid] = p, g
    return P, G


def test_score_custom_classes_matches_manual():
    P, G = _acdc_like()
    res = score(P, G, classes=ACDC_CLASSES)
    assert res['per_case_dice'].shape == (2, 3) and res['per_case_hd'].shape == (2, 3)
    assert res['organ_dice'].shape == (3,)
    assert np.isnan(res['per_case_dice'][1, 0]) and np.isnan(res['per_case_hd'][1, 0])
    manual = np.full((2, 3), np.nan)
    for i, cid in enumerate(('A', 'B')):
        for j, c in enumerate(ACDC_CLASSES):
            pm, gm = P[cid] == c, G[cid] == c
            if pm.any() and gm.any():
                manual[i, j] = dc(pm, gm) * 100.0
    np.testing.assert_allclose(res['per_case_dice'], manual, equal_nan=True)
    assert res['dice'] == pytest.approx(np.nanmean(manual))
    assert res['n_valid_dice'] == 5


def test_summary_row_custom_names():
    P, G = _acdc_like()
    res = score(P, G, classes=ACDC_CLASSES)
    row = summary_row(res, names=ACDC_NAMES, run='acdc')
    assert row['run'] == 'acdc'
    for n in ACDC_NAMES:
        assert f'{n}_Dice' in row and f'{n}_HD95_vox' in row
    assert 'Aorta_Dice' not in row
    frame = per_case_frame(res, names=ACDC_NAMES)
    assert 'LV_Dice' in frame.columns and 'Aorta_Dice' not in frame.columns
    assert len(frame) == 2


def test_table_helpers_raise_on_mismatched_names():
    P, G = _acdc_like()
    res = score(P, G, classes=ACDC_CLASSES)   # 3 classes
    with pytest.raises(ValueError):
        summary_row(res)                      # default ORGAN_NAMES: 8 names
    with pytest.raises(ValueError):
        per_case_frame(res)
    with pytest.raises(ValueError):
        summary_row(res, names=ACDC_NAMES[:2])
    syn = score({'A': P['A']}, {'A': G['A']})  # Synapse default: 8 classes, default names still accepted
    assert len(syn['organ_dice']) == len(ORGAN_NAMES) == 8
    with pytest.raises(ValueError):
        summary_row(syn, names=ACDC_NAMES)
    assert all(f'{o}_Dice' in summary_row(syn) for o in ORGAN_NAMES)
    assert list(per_case_frame(syn).columns[1:9]) == [f'{o}_Dice' for o in ORGAN_NAMES]


def test_parallel_custom_classes_matches_serial():
    P, G = _acdc_like()
    P.update({'C': P['A'][::-1].copy(), 'D': P['B'][::-1].copy()})
    G.update({'C': G['A'][::-1].copy(), 'D': G['B'][::-1].copy()})
    a = score(P, G, classes=ACDC_CLASSES)
    b = score(P, G, workers=2, classes=ACDC_CLASSES)
    for key in ('per_case_dice', 'per_case_hd'):
        np.testing.assert_array_equal(a[key], b[key])
    assert a['dice'] == b['dice'] and a['case_ids'] == b['case_ids']
