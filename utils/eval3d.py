"""
AsymPT: single shared 3D per-case evaluation for Synapse (8 organs).

Every reported number (baseline, post-processing study, held-out validation
during fine-tuning, final test table) MUST come from `score()` in this module.

Protocol
--------
* Predictions: single-pass, unaugmented `model(x)['seg']` -> argmax. No TTA.
* Slices are stacked into a (Z, H, W) volume per case, sorted by slice index.
* Organs 1..8 (background excluded). For each (case, organ):
    - GT empty and prediction empty  -> Dice NaN, HD95 NaN  (skipped)
    - exactly one of them empty      -> Dice 0,   HD95 NaN  (HD95 skipped)
    - both present                   -> medpy dc / hd95
* HD95 is in VOXELS at the 224x224 in-plane resolution (no spacing). Label it
  "(vox)", never "mm".
* Headline aggregate: nanmean over ALL valid (case, organ) values.
  Spread: std over the per-case means (nanmean over organs per case),
  ddof=1, i.e. across the n cases (12 on the test set).
"""

import contextlib
import warnings
from collections import defaultdict
from typing import Callable, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import ndimage

ORGANS: Tuple[int, ...] = tuple(range(1, 9))
ORGAN_NAMES: Tuple[str, ...] = (
    'Aorta', 'Gallbladder', 'Left Kidney', 'Right Kidney',
    'Liver', 'Pancreas', 'Spleen', 'Stomach',
)
# Organs that receive LCC in the "selective" variant (gallbladder=2 and
# pancreas=6 are left untouched).
SELECTIVE_LCC_ORGANS: Tuple[int, ...] = (1, 3, 4, 5, 7, 8)

_STRUCT_26 = np.ones((3, 3, 3), dtype=bool)  # full 3x3x3 (26-connectivity)

TEST_CASES: Tuple[str, ...] = (
    'case0001', 'case0002', 'case0003', 'case0004', 'case0008', 'case0022',
    'case0025', 'case0029', 'case0032', 'case0035', 'case0036', 'case0038',
)


# ─────────────────────────────────────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def predict_cases(model: torch.nn.Module, loader, device) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Run single-pass inference and return per-case (Z, H, W) volumes.

    Returns:
        P, G: dicts case_id -> uint8 array (Z, H, W), slices sorted by index.
    """
    was_training = model.training
    model.eval()
    pred_sl, gt_sl = defaultdict(list), defaultdict(list)
    for batch in loader:
        x = batch['image'].to(device, non_blocking=True)
        p = torch.argmax(model(x)['seg'], dim=1).cpu().numpy().astype(np.uint8)
        g = batch['label']
        g = (g.cpu().numpy() if torch.is_tensor(g) else np.asarray(g)).astype(np.uint8)
        slices = batch['slice']
        slices = slices.tolist() if torch.is_tensor(slices) else list(slices)
        for k, cid in enumerate(batch['case']):
            pred_sl[cid].append((int(slices[k]), p[k]))
            gt_sl[cid].append((int(slices[k]), g[k]))
    if was_training:
        model.train()

    P, G = {}, {}
    for cid in sorted(pred_sl):
        order = sorted(range(len(pred_sl[cid])), key=lambda i: pred_sl[cid][i][0])
        idx = [pred_sl[cid][i][0] for i in order]
        if len(set(idx)) != len(idx):
            raise ValueError(f'{cid}: duplicate slice indices in loader output')
        P[cid] = np.stack([pred_sl[cid][i][1] for i in order])
        G[cid] = np.stack([gt_sl[cid][i][1] for i in order])
    return P, G


# ─────────────────────────────────────────────────────────────────────────────
# Post-processing (3D connected components, per class)
# ─────────────────────────────────────────────────────────────────────────────
def keep_cc_frac(vol: np.ndarray, frac: float = 0.2, classes: Iterable[int] = ORGANS) -> np.ndarray:
    """Per class, keep every 3D component with size >= frac * largest component.

    Removed voxels become background. Classes not listed are left untouched.
    """
    out = vol.copy()
    for c in classes:
        mask = vol == c
        if not mask.any():
            continue
        lab, n = ndimage.label(mask, structure=_STRUCT_26)
        if n <= 1:
            continue
        sizes = np.bincount(lab.ravel())[1:]  # component sizes, labels 1..n
        keep = np.flatnonzero(sizes >= frac * sizes.max()) + 1
        out[mask & ~np.isin(lab, keep)] = 0
    return out


def keep_largest_cc(vol: np.ndarray, classes: Iterable[int] = ORGANS) -> np.ndarray:
    """Per class, keep only the largest 3D component (26-connectivity)."""
    out = vol.copy()
    for c in classes:
        mask = vol == c
        if not mask.any():
            continue
        lab, n = ndimage.label(mask, structure=_STRUCT_26)
        if n <= 1:
            continue
        sizes = np.bincount(lab.ravel())[1:]
        out[mask & (lab != int(np.argmax(sizes)) + 1)] = 0
    return out


def selective_lcc(vol: np.ndarray) -> np.ndarray:
    """LCC on aorta, kidneys, liver, spleen, stomach; gallbladder/pancreas untouched."""
    return keep_largest_cc(vol, classes=SELECTIVE_LCC_ORGANS)


POST_VARIANTS: Dict[str, Optional[Callable[[np.ndarray], np.ndarray]]] = {
    'base': None,
    'lcc': keep_largest_cc,
    'cc_frac_0.2': lambda v: keep_cc_frac(v, 0.2),
    'cc_frac_0.1': lambda v: keep_cc_frac(v, 0.1),
    'selective_lcc': selective_lcc,
}


# ─────────────────────────────────────────────────────────────────────────────
# Scoring
# ─────────────────────────────────────────────────────────────────────────────
def _case_organ_metrics(pm: np.ndarray, gm: np.ndarray) -> Tuple[float, float]:
    from medpy.metric.binary import dc, hd95
    p_any, g_any = bool(pm.any()), bool(gm.any())
    if not p_any and not g_any:
        return np.nan, np.nan
    if not p_any or not g_any:
        return 0.0, np.nan
    return float(dc(pm, gm)), float(hd95(pm, gm))


def score(P: Dict[str, np.ndarray], G: Dict[str, np.ndarray],
          post: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> Dict:
    """Per-case 3D Dice / HD95 (vox) over organs 1..8 (see module docstring).

    Args:
        P, G: case_id -> (Z, H, W) label volumes (same keys, same shapes).
        post: optional callable applied to each prediction volume.

    Returns dict with:
        dice, dice_std, hd95, hd95_std     headline (Dice in %, HD95 in vox)
        organ_dice (8,), organ_hd (8,)     per-organ nanmean over cases
        per_case_dice, per_case_hd         (n_cases, 8) arrays (Dice in %)
        case_ids                           row order of the per-case arrays
        dice_organ_mean, hd95_organ_mean   mean of organ means (diagnostic only)
        n_valid_dice, n_valid_hd           number of valid case-organ values
    """
    if sorted(P) != sorted(G):
        raise ValueError(f'P/G case mismatch: {sorted(P)} vs {sorted(G)}')
    case_ids = sorted(P)
    D = np.full((len(case_ids), len(ORGANS)), np.nan)
    H = np.full((len(case_ids), len(ORGANS)), np.nan)
    for i, cid in enumerate(case_ids):
        pv, gv = P[cid], G[cid]
        if pv.shape != gv.shape:
            raise ValueError(f'{cid}: shape mismatch {pv.shape} vs {gv.shape}')
        if post is not None:
            pv = post(pv)
        for j, c in enumerate(ORGANS):
            D[i, j], H[i, j] = _case_organ_metrics(pv == c, gv == c)
    D *= 100.0

    with _quiet_nanmean():
        case_d = np.nanmean(D, axis=1)
        case_h = np.nanmean(H, axis=1)
        organ_d = np.nanmean(D, axis=0)
        organ_h = np.nanmean(H, axis=0)
        res = {
            # Headline = nanmean over all valid case-organ values.
            'dice': float(np.nanmean(D)),
            'hd95': float(np.nanmean(H)),
            # Spread = std of per-case means across cases, ddof=1.
            'dice_std': float(np.nanstd(case_d, ddof=1)) if np.isfinite(case_d).sum() > 1 else np.nan,
            'hd95_std': float(np.nanstd(case_h, ddof=1)) if np.isfinite(case_h).sum() > 1 else np.nan,
            'organ_dice': organ_d,
            'organ_hd': organ_h,
            'per_case_dice': D,
            'per_case_hd': H,
            'case_ids': case_ids,
            'dice_organ_mean': float(np.nanmean(organ_d)),
            'hd95_organ_mean': float(np.nanmean(organ_h)),
            'n_valid_dice': int(np.isfinite(D).sum()),
            'n_valid_hd': int(np.isfinite(H).sum()),
        }
    return res


@contextlib.contextmanager
def _quiet_nanmean():
    """Silence 'Mean of empty slice' warnings (all-NaN rows/cols -> NaN)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        yield


# ─────────────────────────────────────────────────────────────────────────────
# Table helpers (keep column names identical across every CSV)
# ─────────────────────────────────────────────────────────────────────────────
def summary_row(res: Dict, **labels) -> Dict:
    """Flat row: labels + Dice/Dice_std/HD95/HD95_std + 8 organ Dice + 8 organ HD95."""
    row = dict(labels)
    row.update({
        'Dice': round(res['dice'], 2),
        'Dice_std': round(res['dice_std'], 2),
        'HD95_vox': round(res['hd95'], 2),
        'HD95_std_vox': round(res['hd95_std'], 2),
    })
    for name, v in zip(ORGAN_NAMES, res['organ_dice']):
        row[f'{name}_Dice'] = round(float(v), 2)
    for name, v in zip(ORGAN_NAMES, res['organ_hd']):
        row[f'{name}_HD95_vox'] = round(float(v), 2)
    return row


def per_case_frame(res: Dict):
    """(n_cases x 8) Dice and HD95 (vox) per case as a DataFrame."""
    import pandas as pd
    rows = []
    for i, cid in enumerate(res['case_ids']):
        r = {'Case': cid}
        for j, name in enumerate(ORGAN_NAMES):
            r[f'{name}_Dice'] = round(float(res['per_case_dice'][i, j]), 2)
        for j, name in enumerate(ORGAN_NAMES):
            r[f'{name}_HD95_vox'] = round(float(res['per_case_hd'][i, j]), 2)
        with _quiet_nanmean():
            r['Mean_Dice'] = round(float(np.nanmean(res['per_case_dice'][i])), 2)
            r['Mean_HD95_vox'] = round(float(np.nanmean(res['per_case_hd'][i])), 2)
        rows.append(r)
    return pd.DataFrame(rows)


def load_ema_checkpoint(model: torch.nn.Module, ckpt_path, device='cpu') -> Dict:
    """Load `model_state_dict`, then overwrite parameters with the EMA shadow.

    Accepts both EMA layouts used in this repo ('shadow' from the notebook EMA,
    'shadow_params' from utils.ema.EMAModel). Returns the checkpoint dict.
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    ema_state = ckpt.get('ema_state_dict') or {}
    shadow = ema_state.get('shadow', ema_state.get('shadow_params', {}))
    n = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in shadow:
                p.data.copy_(shadow[name].to(device=p.device, dtype=p.dtype))
                n += 1
    ckpt['_ema_params_applied'] = n
    return ckpt


def check_eval_loader(loader) -> None:
    """Global rule 2: eval loaders are unshuffled and carry case/slice keys."""
    from torch.utils.data import SequentialSampler
    if not isinstance(loader.sampler, SequentialSampler):
        raise AssertionError('Evaluation loader must use shuffle=False')
    b = next(iter(loader))
    for key in ('case', 'slice'):
        if key not in b:
            raise AssertionError(f"Evaluation batch is missing '{key}'")
