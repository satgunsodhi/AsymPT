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
* `score_native()` scores the same predictions after nearest-neighbour
  upsampling to the stored label resolution (512x512 for Synapse), as in
  TransUNet's evaluation; use it when comparing with published Dice. The
  upsampling is the inverse of the dataset's own 'nearest' downsampling (see
  `native_index`), so a prediction equal to the 224x224 label maps back onto
  the native label as closely as the 224 grid allows.
* Headline aggregate: nanmean over ALL valid (case, organ) values.
  Spread: std over the per-case means (nanmean over organs per case),
  ddof=1, i.e. across the n cases (12 on the test set).
"""

import contextlib
import functools
import warnings
from collections import defaultdict
from typing import Callable, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

ORGANS: Tuple[int, ...] = tuple(range(1, 9))
ORGAN_NAMES: Tuple[str, ...] = (
    'Aorta', 'Gallbladder', 'Left Kidney', 'Right Kidney',
    'Liver', 'Pancreas', 'Spleen', 'Stomach',
)
ACDC_CLASSES: Tuple[int, ...] = (1, 2, 3)
ACDC_NAMES: Tuple[str, ...] = ('RV', 'Myo', 'LV')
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
        collect_slices(pred_sl, gt_sl, batch, torch.argmax(model(x)['seg'], dim=1))
    if was_training:
        model.train()
    return stack_cases(pred_sl, gt_sl)


def collect_slices(pred_sl, gt_sl, batch, pred: torch.Tensor) -> None:
    """Append one batch of (slice index, 2D map) pairs to per-case lists."""
    p = pred.cpu().numpy().astype(np.uint8)
    g = batch['label']
    g = (g.cpu().numpy() if torch.is_tensor(g) else np.asarray(g)).astype(np.uint8)
    slices = batch['slice']
    slices = slices.tolist() if torch.is_tensor(slices) else list(slices)
    for k, cid in enumerate(batch['case']):
        pred_sl[cid].append((int(slices[k]), p[k]))
        gt_sl[cid].append((int(slices[k]), g[k]))


def stack_cases(pred_sl, gt_sl) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Per-case lists of (slice index, 2D map) -> (Z, H, W) volumes sorted by slice index."""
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


def _case_metrics(pv: np.ndarray, gv: np.ndarray, classes: Sequence[int] = ORGANS):
    """(Dice, HD95) per class of one case (module level so worker processes can import it)."""
    return [_case_organ_metrics(pv == c, gv == c) for c in classes]


def _map_cases(pvs, gvs, workers: int, classes: Sequence[int] = ORGANS):
    """_case_metrics over cases, in order; `workers` > 1 runs the cases in separate processes.

    Each value is computed by the same code either way, so the result does not depend on
    `workers` (only the wall time does: medpy's HD95 is single-threaded and CPU-bound)."""
    if workers <= 1 or len(pvs) <= 1:
        return [_case_metrics(pv, gv, classes) for pv, gv in zip(pvs, gvs)]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    # forkserver / spawn: never fork a parent that holds CUDA or OpenMP state
    ctx = mp.get_context('forkserver' if 'forkserver' in mp.get_all_start_methods() else 'spawn')
    with ProcessPoolExecutor(max_workers=min(workers, len(pvs)), mp_context=ctx) as ex:
        return list(ex.map(functools.partial(_case_metrics, classes=tuple(classes)), pvs, gvs))


def score(P: Dict[str, np.ndarray], G: Dict[str, np.ndarray],
          post: Optional[Callable[[np.ndarray], np.ndarray]] = None, workers: int = 1,
          classes: Sequence[int] = ORGANS) -> Dict:
    """Per-case 3D Dice / HD95 (vox) over `classes` (default organs 1..8; see module docstring).

    Args:
        P, G: case_id -> (Z, H, W) label volumes (same keys, same shapes).
        post: optional callable applied to each prediction volume.
        workers: processes used for the per-case metrics (1 = in this process).
            Only the speed changes; the numbers are identical.
        classes: label values scored, in column order (default Synapse organs 1..8;
            ACDC_CLASSES = (1, 2, 3) for RV / Myo / LV).

    Returns dict with:
        dice, dice_std, hd95, hd95_std     headline (Dice in %, HD95 in vox)
        organ_dice (C,), organ_hd (C,)     per-class nanmean over cases (C = len(classes))
        per_case_dice, per_case_hd         (n_cases, C) arrays (Dice in %)
        case_ids                           row order of the per-case arrays
        dice_organ_mean, hd95_organ_mean   mean of organ means (diagnostic only)
        n_valid_dice, n_valid_hd           number of valid case-class values
    """
    if sorted(P) != sorted(G):
        raise ValueError(f'P/G case mismatch: {sorted(P)} vs {sorted(G)}')
    classes = tuple(classes)
    case_ids = sorted(P)
    pvs, gvs = [], []
    for cid in case_ids:
        pv, gv = P[cid], G[cid]
        if pv.shape != gv.shape:
            raise ValueError(f'{cid}: shape mismatch {pv.shape} vs {gv.shape}')
        pvs.append(post(pv) if post is not None else pv)
        gvs.append(gv)
    metrics = np.array(_map_cases(pvs, gvs, workers, classes), dtype=float).reshape(len(case_ids), len(classes), 2)
    D, H = metrics[:, :, 0].copy(), metrics[:, :, 1].copy()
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
def _check_names(names: Sequence[str], n_classes: int) -> None:
    if len(names) != n_classes:
        raise ValueError(f'{len(names)} class names for {n_classes} scored classes: pass the names '
                         f'that match score(classes=...), e.g. names=ACDC_NAMES for classes=ACDC_CLASSES')


def summary_row(res: Dict, *, names: Sequence[str] = ORGAN_NAMES, **labels) -> Dict:
    """Flat row: labels + Dice/Dice_std/HD95/HD95_std + per-class Dice + per-class HD95.

    `names` (keyword-only, so it cannot collide with a label) names the score()
    columns in order: ORGAN_NAMES for Synapse, ACDC_NAMES for ACDC. ValueError
    if their number differs from the number of scored classes."""
    _check_names(names, len(res['organ_dice']))
    row = dict(labels)
    row.update({
        'Dice': round(res['dice'], 2),
        'Dice_std': round(res['dice_std'], 2),
        'HD95_vox': round(res['hd95'], 2),
        'HD95_std_vox': round(res['hd95_std'], 2),
    })
    for name, v in zip(names, res['organ_dice']):
        row[f'{name}_Dice'] = round(float(v), 2)
    for name, v in zip(names, res['organ_hd']):
        row[f'{name}_HD95_vox'] = round(float(v), 2)
    return row


def per_case_frame(res: Dict, names: Sequence[str] = ORGAN_NAMES):
    """(n_cases x C) Dice and HD95 (vox) per case as a DataFrame; `names` as in summary_row."""
    import pandas as pd
    _check_names(names, np.shape(res['per_case_dice'])[1])
    rows = []
    for i, cid in enumerate(res['case_ids']):
        r = {'Case': cid}
        for j, name in enumerate(names):
            r[f'{name}_Dice'] = round(float(res['per_case_dice'][i, j]), 2)
        for j, name in enumerate(names):
            r[f'{name}_HD95_vox'] = round(float(res['per_case_hd'][i, j]), 2)
        with _quiet_nanmean():
            r['Mean_Dice'] = round(float(np.nanmean(res['per_case_dice'][i])), 2)
            r['Mean_HD95_vox'] = round(float(np.nanmean(res['per_case_hd'][i])), 2)
        rows.append(r)
    return pd.DataFrame(rows)


def load_ema_checkpoint(model: torch.nn.Module, ckpt_path, device='cpu') -> Dict:
    """Load `model_state_dict`, then overwrite parameters (and BN buffers, when
    the EMA tracked them) with the EMA shadow.

    Accepts both EMA layouts used in this repo ('shadow' from ConstantEMA /
    WarmupEMA, 'shadow_params' from asympt.utils.ema.EMAModel). Older
    checkpoints hold parameters only; their buffers stay as in the model state.
    Returns the checkpoint dict with '_ema_params_applied' / '_ema_buffers_applied'.
    """
    # Own training checkpoint (history / RNG / config), so the full pickle is needed
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    ema_state = ckpt.get('ema_state_dict') or {}
    shadow = ema_state.get('shadow', ema_state.get('shadow_params', {}))
    n_p = n_b = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in shadow:
                p.data.copy_(shadow[name].to(device=p.device, dtype=p.dtype))
                n_p += 1
        for name, b in model.named_buffers():
            if name in shadow:
                b.data.copy_(shadow[name].to(device=b.device, dtype=b.dtype))
                n_b += 1
    ckpt['_ema_params_applied'] = n_p
    ckpt['_ema_buffers_applied'] = n_b
    return ckpt


def model_kwargs_from_checkpoint(checkpoint: Dict) -> Dict:
    """AsymPT constructor arguments recorded in a checkpoint ('args' from
    train.py, 'config' from train_scratch / finetune); defaults otherwise.
    Ablation flags (asympt.models.ABLATION_KEYS) are copied when present, so a
    variant is rebuilt as itself; checkpoints without them rebuild v4."""
    cfg = dict(checkpoint.get('config') or {})
    cfg.update(checkpoint.get('args') or {})
    kw = {'num_classes': cfg.get('num_classes', 9),
          'img_size': cfg.get('img_size', 224),
          'swin_num_blocks': cfg.get('swin_num_blocks', 6)}
    for key in ('hybrid_out_channels', 'bottleneck_channels', 'decoder_channels', 'dropout_rate'):
        if key in cfg:
            kw[key] = list(cfg[key]) if key == 'decoder_channels' else cfg[key]
    # Architecture ablation flags: absent in older checkpoints (those are v4).
    from asympt.models.asympt import ABLATION_KEYS  # local import: keeps eval3d import light
    for key in ABLATION_KEYS:
        if key in cfg:
            kw[key] = cfg[key]
    return kw


# ─────────────────────────────────────────────────────────────────────────────
# Native-resolution scoring (TransUNet protocol)
# ─────────────────────────────────────────────────────────────────────────────
def load_native_labels(vol_dir, cases: Optional[Iterable[str]] = None) -> Dict[str, np.ndarray]:
    """Ground-truth label volumes at their stored resolution (e.g. Z x 512 x 512).

    Reads `<case>.npy.h5` / `<case>.h5` files (dataset 'label') from `vol_dir`.
    """
    import os
    import h5py
    keep = None if cases is None else set(cases)
    out = {}
    for fname in sorted(os.listdir(vol_dir)):
        if not fname.endswith('.h5'):
            continue
        cid = fname.replace('.npy.h5', '').replace('.h5', '')
        if keep is not None and cid not in keep:
            continue
        with h5py.File(os.path.join(vol_dir, fname), 'r') as f:
            out[cid] = f['label'][:].astype(np.uint8)
    return out


def native_index(native: int, small: int) -> np.ndarray:
    """Nearest-neighbour upsampling index from a `small` grid back to `native` pixels.

    The 224x224 labels were made with F.interpolate(mode='nearest')
    (SynapseSliceDataset._prep), so small pixel i holds native pixel src[i].
    Native pixel n takes the small pixel whose src is closest to n. src is read
    from torch itself, so it matches the downsampling exactly. (scipy's
    zoom(order=0) uses a different grid: it lands predictions about one native
    pixel off and caps a perfect prediction at ~94.7 mean Dice on Synapse.)
    """
    ramp = torch.arange(native, dtype=torch.float32).view(1, 1, 1, native)
    src = F.interpolate(ramp, size=(1, small), mode='nearest')[0, 0, 0].numpy()
    return np.abs(src[None, :] - np.arange(native)[:, None]).argmin(axis=1)


def to_native_resolution(P: Dict[str, np.ndarray], G_native: Dict[str, np.ndarray],
                         post: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> Dict[str, np.ndarray]:
    """Upsample (Z, h, w) predictions to the native (Z, H, W) label grid.

    Post-processing (if any) runs at the prediction resolution first, then each
    slice is upsampled with nearest neighbour along `native_index` (the inverse
    of the dataset's downsampling).
    """
    out = {}
    for cid, pv in P.items():
        if cid not in G_native:
            raise ValueError(f'{cid}: no native label volume')
        pv = post(pv) if post is not None else pv
        Z, H, W = G_native[cid].shape
        if pv.shape[0] != Z:
            raise ValueError(f'{cid}: {pv.shape[0]} predicted slices vs {Z} native slices')
        if pv.shape[1:] == (H, W):
            out[cid] = pv
            continue
        iy, ix = native_index(H, pv.shape[1]), native_index(W, pv.shape[2])
        out[cid] = np.ascontiguousarray(pv[:, iy][:, :, ix]).astype(np.uint8)
    return out


def score_native(P: Dict[str, np.ndarray], G_native: Dict[str, np.ndarray],
                 post: Optional[Callable[[np.ndarray], np.ndarray]] = None, workers: int = 1) -> Dict:
    """score() after upsampling predictions to the native label resolution.

    Dice is then comparable with published TransUNet-protocol numbers; HD95 is
    in voxels of the native grid (TransUNet's medpy hd95 call passes no spacing).
    """
    return score(to_native_resolution(P, G_native, post=post), G_native, workers=workers)


def check_eval_loader(loader) -> None:
    """Global rule 2: eval loaders are unshuffled and carry case/slice keys."""
    from torch.utils.data import SequentialSampler
    if not isinstance(loader.sampler, SequentialSampler):
        raise AssertionError('Evaluation loader must use shuffle=False')
    b = next(iter(loader))
    for key in ('case', 'slice'):
        if key not in b:
            raise AssertionError(f"Evaluation batch is missing '{key}'")
