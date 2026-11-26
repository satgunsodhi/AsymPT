"""
AsymPT: stage-wise parameter / FLOP breakdown (Paper Table IV).

Same computation that used to live inline in the notebook profiling cell.
"""

from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode


def _flops(fn, *args, **kwargs):
    with FlopCounterMode(display=False) as fc:
        out = fn(*args, **kwargs)
    return out, fc.get_total_flops()


def _count(module) -> int:
    return sum(p.numel() for p in module.parameters())


@torch.no_grad()
def profile_totals(model, x: torch.Tensor) -> Dict[str, float]:
    """Total parameters and forward FLOPs of the whole model on input x.

    Unlike profile_table_iv this does not touch individual stages, so it works
    for every ablation variant (conv bottleneck, no GCV, no 28x28 attention).
    """
    m = model.eval()
    _, flops = _flops(m, x)
    return {'params': _count(m), 'flops': flops}


@torch.no_grad()
def profile_table_iv(model, x: torch.Tensor) -> Tuple['object', Dict[str, float]]:
    """Profile an AsymPT model (eval mode, no deep supervision) on input x.

    For the default (v4) architecture only: it re-runs the default stages one
    by one (f4_gate, swin_bottleneck, gcv_injector, the upsampled 112x112 skip
    through skip_112_proj), so a variant built with the ablation switches
    (ABLATION_KEYS) fails or gets wrong per-stage numbers. For ablation
    variants use profile_totals.

    Returns (DataFrame with the Table IV rows, totals dict with raw
    'params' and 'flops').
    """
    import pandas as pd

    m = model.eval()
    _, total_flops = _flops(m, x)
    enc, enc_flops = _flops(m.encoder, x)
    f1, f2 = m.proj_f1(enc['f1']), m.proj_f2(enc['f2'])
    f3, f4 = m.proj_f3(enc['f3']), m.proj_f4(enc['f4'])
    (hybrid_out, _, _), hyb_flops = _flops(m.hybrid_block, f2)

    f4_up = m.f4_upsample(f4)
    if f4_up.shape[2:] != f3.shape[2:]:
        f4_up = F.interpolate(f4_up, size=f3.shape[2:], mode='bilinear', align_corners=False)
    gate = m.f4_gate(torch.cat([f3.mean(dim=[2, 3]), f4_up.mean(dim=[2, 3])], dim=1))
    f3_fused = f3 + gate.unsqueeze(-1).unsqueeze(-1) * f4_up

    def _swin(t):
        b, g = m.swin_bottleneck(t)
        return m.gcv_injector(b, g), g
    (bott, gcv), swin_flops = _flops(_swin, f3_fused)
    skip_112 = m.skip_112_proj(f1)
    _, dec_flops = _flops(m.decoder, bottleneck_features=bott, skip_hybrid=hybrid_out,
                          skip_encoder=f1, gcv=gcv, skip_112=skip_112,
                          return_deep_supervision=False)
    proj_flops = max(0, total_flops - (enc_flops + hyb_flops + swin_flops + dec_flops))

    total_params = _count(m)
    enc_p, hyb_p = _count(m.encoder), _count(m.hybrid_block)
    swin_p = _count(m.swin_bottleneck) + _count(m.gcv_injector)
    dec_p = _count(m.decoder)
    proj_p = total_params - (enc_p + hyb_p + swin_p + dec_p)

    stages = [
        ('Backbone (EfficientNet-B3)', enc_p, enc_flops),
        ('Parallel Hybrid Block (28x28)', hyb_p, hyb_flops),
        ('Swin Bottleneck (14x14)', swin_p, swin_flops),
        ('AFNet Decoder + Attention', dec_p, dec_flops),
        ('Projections & Context Fusion', proj_p, proj_flops),
        ('Total Model', total_params, total_flops),
    ]
    df = pd.DataFrame([{
        'Stage': name,
        'Params': p,
        'Params (M)': round(p / 1e6, 2),
        'FLOPs (G)': round(f / 1e9, 2),
        'Param Share (%)': round(p / total_params * 100, 1),
        'FLOP Share (%)': round(f / total_flops * 100, 1),
    } for name, p, f in stages])
    return df, {'params': total_params, 'flops': total_flops}
