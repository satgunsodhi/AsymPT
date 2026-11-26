"""Ablation switches: the default model must stay bit-identical to the v4 package code."""
import hashlib

import pytest
import torch

from asympt.models import AsymPT


def _v4():
    torch.manual_seed(0)
    return AsymPT(pretrained=False, use_deep_supervision=False).eval()


def _fingerprint(model):
    keys = "\n".join(f"{k}:{tuple(v.shape)}" for k, v in model.state_dict().items())
    x = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        seg = model(x)["seg"]
    return {
        "params": sum(p.numel() for p in model.parameters()),
        "keys_hash": hashlib.sha256(keys.encode()).hexdigest(),
        "out_sum": float(seg.sum()),
        "out_abs": float(seg.abs().sum()),
    }


# Captured at commit ca39a56 (the v4 package code). Never re-capture these to make a test pass.
GOLDEN_PARAMS = 20_129_745
GOLDEN_KEYS_HASH = "9b2783b90d48d907c2344edfc733350cae0301da76510bbaf8b89dd68858598a"
GOLDEN_OUT_SUM = -8352.0283203125
GOLDEN_OUT_ABS = 16312.314453125


def test_v4_default_fingerprint():
    fp = _fingerprint(_v4())
    assert fp["params"] == GOLDEN_PARAMS
    assert fp["keys_hash"] == GOLDEN_KEYS_HASH
    assert fp["out_sum"] == pytest.approx(GOLDEN_OUT_SUM, rel=1e-4)
    assert fp["out_abs"] == pytest.approx(GOLDEN_OUT_ABS, rel=1e-4)
