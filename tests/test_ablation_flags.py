"""Ablation switches: the default model must stay bit-identical to the v4 package code."""
import hashlib

import pytest
import torch
import torch.nn as nn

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


def _n_params(model):
    return sum(p.numel() for p in model.parameters())


def test_stem_skip_uses_the_112_map():
    m = AsymPT(pretrained=False, use_deep_supervision=False, skip_112_source="stem").eval()
    assert m.encoder.out_indices == (0, 1, 2, 3, 4)
    proj = m.skip_112_proj
    assert isinstance(proj, nn.Sequential)
    conv = proj[0]
    assert isinstance(conv, nn.Conv2d)
    assert (conv.in_channels, conv.out_channels, conv.kernel_size) == (24, 32, (1, 1))
    assert conv.bias is None
    assert isinstance(proj[1], nn.BatchNorm2d)
    assert isinstance(proj[2], nn.SiLU)
    assert not any(isinstance(layer, nn.Upsample) for layer in proj)
    with torch.no_grad():
        seg = m(torch.randn(2, 3, 224, 224))["seg"]
    assert seg.shape == (2, 9, 224, 224)


def test_stem_skip_param_delta():
    default = AsymPT(pretrained=False, use_deep_supervision=False)
    stem = AsymPT(pretrained=False, use_deep_supervision=False, skip_112_source="stem")
    expected = (24 * 32 + 2 * 32) - (64 * 32 * 9 + 2 * 32)
    assert _n_params(stem) - _n_params(default) == expected


def test_unknown_skip_source_raises():
    with pytest.raises(ValueError):
        AsymPT(pretrained=False, skip_112_source="foo")


def test_no_attn28_has_no_transformer_branch():
    default = AsymPT(pretrained=False, use_deep_supervision=False)
    m = AsymPT(pretrained=False, use_deep_supervision=False, attn_28=False).eval()
    assert not hasattr(m.hybrid_block, "trans_branch")
    assert not hasattr(m.hybrid_block, "fusion")
    assert _n_params(default) - _n_params(m) == 414_920 + 49_696
    with torch.no_grad():
        seg = m(torch.randn(2, 3, 224, 224))["seg"]
    assert seg.shape == (2, 9, 224, 224)


def test_concat_fusion_drops_only_the_gate():
    default = AsymPT(pretrained=False, use_deep_supervision=False)
    m = AsymPT(pretrained=False, use_deep_supervision=False, fusion="concat").eval()
    assert _n_params(default) - _n_params(m) == 16_672
    assert not hasattr(m.hybrid_block.fusion, "gate")
    assert hasattr(m.hybrid_block.fusion, "fusion_conv")
    with torch.no_grad():
        seg = m(torch.randn(2, 3, 224, 224))["seg"]
    assert seg.shape == (2, 9, 224, 224)


def test_bad_fusion_args_raise():
    with pytest.raises(ValueError):
        AsymPT(pretrained=False, fusion="sum")
    with pytest.raises(ValueError):
        AsymPT(pretrained=False, attn_28=False, fusion="concat")
