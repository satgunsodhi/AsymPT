"""The faster BoundaryLoss must give exactly the loss of the original implementation."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

from asympt.utils.losses import BoundaryLoss, CombinedLoss, DeepSupervisionLoss


def _reference_maps(target, num_classes):
    """The original (pre-optimisation) _compute_distance_maps, verbatim logic."""
    B, H, W = target.shape
    dist_maps = torch.zeros(B, num_classes, H, W, dtype=torch.float32)
    t = target.cpu().numpy()
    for b in range(B):
        for c in range(num_classes):
            mask = (t[b] == c).astype(np.float64)
            if mask.sum() == 0:
                dist_maps[b, c] = 1.0
            elif mask.sum() == mask.size:
                dist_maps[b, c] = -1.0
            else:
                pos, neg = distance_transform_edt(1 - mask), distance_transform_edt(mask)
                dist_maps[b, c] = torch.from_numpy((pos - neg) / max(pos.max(), neg.max(), 1e-8)).float()
    return dist_maps


def _reference_loss(pred, target, num_classes):
    d = _reference_maps(target, num_classes)
    p = F.softmax(pred, dim=1)
    return sum((p[:, c] * d[:, c]).mean() for c in range(1, num_classes)) / (num_classes - 1)


def _labels(seed=0, B=6, H=48):
    g = torch.Generator().manual_seed(seed)
    t = torch.zeros(B, H, H, dtype=torch.long)
    for b in range(B):
        for c in torch.randperm(9, generator=g)[: 1 + b % 5].tolist():
            y, x = torch.randint(0, H - 12, (2,), generator=g).tolist()
            t[b, y:y + 12, x:x + 12] = c
    t[0] = 3                     # a full-image class
    return t


def test_maps_match_reference_for_used_classes():
    t = _labels()
    new = BoundaryLoss(9)._compute_distance_maps(t)
    ref = _reference_maps(t, 9)
    assert torch.equal(new[:, 1:], ref[:, 1:])
    with_bg = BoundaryLoss(9, include_background=True)._compute_distance_maps(t)
    assert torch.equal(with_bg, ref)


def test_loss_matches_reference_exactly():
    t = _labels(1)
    pred = torch.randn(t.shape[0], 9, *t.shape[1:], generator=torch.Generator().manual_seed(2))
    assert torch.equal(BoundaryLoss(9)(pred, t), _reference_loss(pred, t, 9))


def test_cache_reused_only_for_the_same_tensor_object():
    bl = BoundaryLoss(9)
    t = _labels(3)
    a = bl._compute_distance_maps(t)
    assert bl._compute_distance_maps(t) is a                 # same object: reused
    t2 = t.clone()                                           # same values, new object: recomputed
    b = bl._compute_distance_maps(t2)
    assert b is not a and torch.equal(a, b)
    t2[:] = 0                                                # in-place change: recomputed
    assert torch.equal(bl._compute_distance_maps(t2)[:, 1:], torch.ones_like(b[:, 1:]))


def test_deep_supervision_total_unchanged():
    t = _labels(4)
    g = torch.Generator().manual_seed(5)
    out = {k: torch.randn(t.shape[0], 9, *t.shape[1:], generator=g) for k in ('seg', 'ds1', 'ds2')}
    base = CombinedLoss(9, dice_weight=1.5, ce_weight=1.0, focal_weight=0.3, boundary_weight=0.5, label_smoothing=0.05)
    got = DeepSupervisionLoss(base, weights=[1.0, 0.4, 0.2])(out, t)['total']
    # Same total with the boundary term replaced by the reference implementation
    base0 = CombinedLoss(9, dice_weight=1.5, ce_weight=1.0, focal_weight=0.3, boundary_weight=0.0, label_smoothing=0.05)
    want = sum(w * (base0(out[k], t)['total'] + 0.5 * _reference_loss(out[k], t, 9))
               for k, w in zip(('seg', 'ds1', 'ds2'), (1.0, 0.4, 0.2)))
    assert torch.allclose(got, want, rtol=0, atol=1e-6)
