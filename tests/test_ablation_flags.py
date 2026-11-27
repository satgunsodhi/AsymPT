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


def test_encoder_stage_index_naming():
    from asympt.models import EfficientNetEncoder
    enc = EfficientNetEncoder(pretrained=False, out_indices=(0, 1, 2, 3, 4))
    assert enc.get_output_channels() == {'f0': 24, 'f1': 32, 'f2': 48, 'f3': 136, 'f4': 384}
    default = EfficientNetEncoder(pretrained=False)
    assert set(default.get_output_channels()) == {'f1', 'f2', 'f3', 'f4'}


def test_no_attn28_return_features():
    m = AsymPT(pretrained=False, use_deep_supervision=False, attn_28=False).eval()
    with torch.no_grad():
        out = m(torch.randn(2, 3, 224, 224), return_features=True)
    assert out['trans_feat'] is None
    assert out['hybrid_out'].shape == (2, 128, 28, 28)
    assert out['cnn_feat'].shape == (2, 128, 28, 28)


def test_conv_bottleneck_matches_swin_size():
    from asympt.models.dual_swin_block import ConvBottleneck
    m = ConvBottleneck(256, 4)
    assert abs(_n_params(m) - 4_814_000) <= 0.05 * 4_814_000
    feats, gcv = m(torch.randn(2, 256, 14, 14))
    assert feats.shape == (2, 256, 14, 14)
    assert gcv.shape == (2, 256)
    feats, gcv = ConvBottleneck(256, 4, output_gcv=False)(torch.randn(2, 256, 14, 14))
    assert gcv is None


def test_no_attn14_and_no_attn_variants_run():
    from timm.models.swin_transformer import SwinTransformerBlock
    from asympt.models.dual_swin_block import ConvBottleneck
    x = torch.randn(2, 3, 224, 224)
    a2 = AsymPT(pretrained=False, use_deep_supervision=False, attn_14=False).eval()
    assert isinstance(a2.swin_bottleneck, ConvBottleneck)
    a3 = AsymPT(pretrained=False, use_deep_supervision=False, attn_28=False, attn_14=False).eval()
    with torch.no_grad():
        assert a2(x)["seg"].shape == (2, 9, 224, 224)
        assert a3(x)["seg"].shape == (2, 9, 224, 224)
    assert not any(isinstance(layer, SwinTransformerBlock) for layer in a3.modules())


def test_no_gcv_removes_both_uses():
    default = AsymPT(pretrained=False, use_deep_supervision=False)
    m = AsymPT(pretrained=False, use_deep_supervision=False, use_gcv=False).eval()
    assert not hasattr(m, "gcv_injector")
    assert m.decoder.use_gcv is False
    assert m.swin_bottleneck.output_gcv is False
    assert _n_params(default) - _n_params(m) == 131_584 + 132_096 + 66_304
    with torch.no_grad():
        seg = m(torch.randn(2, 3, 224, 224))["seg"]
    assert seg.shape == (2, 9, 224, 224)


def test_new_flags_default_on():
    m = AsymPT(pretrained=False)
    assert (m.attn_14, m.use_gcv) == (True, True)


def test_ablation_keys_exported():
    from asympt.models import ABLATION_KEYS
    assert ABLATION_KEYS == ('skip_112_source', 'attn_28', 'attn_14', 'fusion', 'use_gcv', 'encoder_name')


def test_old_checkpoint_config_loads_strict():
    from asympt.utils.eval3d import model_kwargs_from_checkpoint
    torch.manual_seed(0)
    src = AsymPT(pretrained=False, use_deep_supervision=False)
    meta = {'config': {'img_size': 224, 'swin_num_blocks': 6}}
    kw = model_kwargs_from_checkpoint(meta)
    assert not set(kw) & {'skip_112_source', 'attn_28', 'attn_14', 'fusion', 'use_gcv', 'encoder_name'}
    rebuilt = AsymPT(pretrained=False, **kw)
    rebuilt.load_state_dict(src.state_dict(), strict=True)


@pytest.mark.parametrize("flags", [
    {'attn_14': False},
    {'skip_112_source': 'stem'},
    {'use_gcv': False},
    {'encoder_name': 'convnext_tiny'},
])
def test_variant_round_trips_through_checkpoint_config(flags):
    from asympt.utils.eval3d import model_kwargs_from_checkpoint
    src = AsymPT(pretrained=False, use_deep_supervision=False, **flags)
    kw = model_kwargs_from_checkpoint({'config': dict(flags)})
    for k, v in flags.items():
        assert kw[k] == v
    rebuilt = AsymPT(pretrained=False, **kw)
    rebuilt.load_state_dict(src.state_dict(), strict=True)
    # flags in 'args' are picked up too
    kw_args = model_kwargs_from_checkpoint({'args': dict(flags)})
    for k, v in flags.items():
        assert kw_args[k] == v


def test_profile_totals_matches_param_count():
    from asympt.utils.profiling import profile_totals
    m = AsymPT(pretrained=False, use_deep_supervision=False, attn_14=False)
    tot = profile_totals(m, torch.randn(1, 3, 224, 224))
    assert tot['params'] == _n_params(m)
    assert tot['flops'] > 0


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


def test_stem_with_explicit_out_indices_raises():
    from asympt.models.encoder import EfficientNetEncoder
    with pytest.raises(ValueError, match='out_indices'):
        EfficientNetEncoder(pretrained=False, out_indices=(1, 2, 3, 4), stem=True)
