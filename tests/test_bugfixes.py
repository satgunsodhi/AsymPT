"""Regression tests for the bug sweep: init, metrics, data, EMA, augmentation, losses, CLI, inference."""
import random
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import torch
from medpy.metric.binary import dc, hd95
from scipy.ndimage import gaussian_filter, zoom

from asympt.models import AsymPT
from asympt.utils.metrics import compute_hausdorff_95


# ── model ────────────────────────────────────────────────────────────────────
def test_init_weights_leaves_encoder_untouched():
    model = AsymPT(num_classes=9, pretrained=False)
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.fill_(0.123)                      # stand-in for loaded ImageNet weights
        dec_before = model.decoder.seg_head[0].weight.clone()
    model._init_weights()
    assert all(torch.all(p == 0.123) for p in model.encoder.parameters())
    assert not torch.equal(model.decoder.seg_head[0].weight, dec_before)   # non-encoder layers re-initialised


def test_classifier_variant_runs():
    from asympt.models import AsymPTClassifier
    m = AsymPTClassifier(num_classes=4, pretrained=False).eval()
    with torch.no_grad():
        out = m(torch.randn(1, 3, 224, 224))
    assert out['logits'].shape == (1, 4)


# ── metrics / evaluation ─────────────────────────────────────────────────────
def test_hd95_matches_medpy():
    rng = np.random.default_rng(0)
    a = np.zeros((64, 64), bool); a[10:30, 10:30] = True
    assert compute_hausdorff_95(a, a) == 0.0
    b = np.zeros_like(a); b[12:32, 10:30] = True
    assert compute_hausdorff_95(a, b) == pytest.approx(hd95(a, b))
    for shape in ((48, 48), (8, 32, 32)):
        for _ in range(10):
            p = gaussian_filter(rng.standard_normal(shape), 2) > 0.1
            g = gaussian_filter(rng.standard_normal(shape), 2) > 0.1
            assert compute_hausdorff_95(p, g) == pytest.approx(hd95(p, g))


def _down_like_dataset(vol, size):
    """(Z, H, W) labels -> (Z, size, size) exactly as SynapseSliceDataset._prep."""
    t = torch.from_numpy(vol).float()[:, None]
    return torch.nn.functional.interpolate(t, size=(size, size), mode='nearest')[:, 0].byte().numpy()


def test_native_resolution_scoring_inverts_the_dataset_downsampling(tmp_path):
    import h5py
    from asympt.utils.eval3d import load_native_labels, native_index, score_native, to_native_resolution
    rng = np.random.default_rng(1)
    G = np.zeros((4, 64, 64), np.uint8); G[:, 10:40, 12:44] = 5; G[1:3, 45:55, 20:30] = 2
    with h5py.File(tmp_path / 'case0001.npy.h5', 'w') as f:
        f['image'] = rng.random(G.shape).astype(np.float32)
        f['label'] = G.astype(np.float32)
    Gn = load_native_labels(str(tmp_path))
    assert list(Gn) == ['case0001'] and np.array_equal(Gn['case0001'], G)
    P = (rng.random((4, 28, 28)) > 0.5).astype(np.uint8) * 5
    up = to_native_resolution({'case0001': P}, Gn)['case0001']
    assert up.shape == G.shape and np.array_equal(up, P[:, native_index(64, 28)][:, :, native_index(64, 28)])
    # Downsampling the upsampled mask the dataset's way gives the prediction back exactly
    assert np.array_equal(_down_like_dataset(up, 28), P)
    res = score_native({'case0001': P}, Gn)
    assert res['organ_dice'][4] == pytest.approx(100 * dc(up == 5, G == 5))
    # 512 <-> 224 (Synapse): every native pixel takes the 224 pixel sampled nearest to it
    idx = native_index(512, 224)
    src = np.floor(np.arange(224) * 512 / 224)          # samples 2-3 native pixels apart, last at 509
    inside = np.arange(512) <= src[-1]
    assert np.abs(src[idx] - np.arange(512))[inside].max() <= 1 and (idx[~inside] == 223).all()


def test_native_round_trip_beats_scipy_zoom():
    """A label shrunk to 224 and upsampled back must stay closer to the original than scipy zoom does."""
    from asympt.utils.eval3d import to_native_resolution
    yy, xx = np.mgrid[:512, :512]
    G = np.stack([((yy - 250 - 7 * k) ** 2 + (xx - 260) ** 2 < 18 ** 2).astype(np.uint8) for k in range(3)])
    small = _down_like_dataset(G, 224)
    ours = to_native_resolution({'c': small}, {'c': G})['c']
    ref = np.stack([zoom(s, (512 / 224, 512 / 224), order=0) for s in small])
    assert dc(ours == 1, G == 1) > dc(ref == 1, G == 1) + 0.02


def test_model_kwargs_from_checkpoint():
    from asympt.utils.eval3d import model_kwargs_from_checkpoint as mk
    assert mk({}) == {'num_classes': 9, 'img_size': 224, 'swin_num_blocks': 6}
    kw = mk({'args': {'num_classes': 9, 'swin_num_blocks': 4, 'decoder_channels': (64, 32, 16, 8)}})
    assert kw['swin_num_blocks'] == 4 and kw['decoder_channels'] == [64, 32, 16, 8]
    assert mk({'config': {'input': 'adj3', 'epochs': 150}})['swin_num_blocks'] == 6


# ── data / augmentation ──────────────────────────────────────────────────────
def test_missing_data_raises(tmp_path):
    from asympt.datasets import CachedSynapseDataset
    with pytest.raises(FileNotFoundError):
        CachedSynapseDataset(str(tmp_path))


def test_scale_crop_zoom_out_pads_instead_of_blurring():
    from asympt.datasets.slice_dataset import SynapseSliceDataset
    from asympt.utils.augmentation import random_scale_crop
    img = torch.randn(3, 64, 64); lab = torch.ones(64, 64, dtype=torch.long)
    random.seed(3)
    out_img, out_lab = random_scale_crop(img, lab, scale_range=(0.8, 0.8), p=1.0)
    assert out_img.shape == img.shape and out_lab.shape == lab.shape
    assert (out_lab == 0).sum() == 64 * 64 - 51 * 51            # 51x51 shrunken slice on a background canvas
    bg = out_img[:, out_lab == 0]                                # canvas: each channel's minimum, not 0
    assert torch.all(bg == out_img.amin(dim=(1, 2))[:, None])

    ds = SynapseSliceDataset.__new__(SynapseSliceDataset)        # augment_pair only needs advanced_augment
    ds.advanced_augment = True
    for seed in range(40):
        random.seed(seed); torch.manual_seed(seed)
        _, l2 = ds.augment_pair(img.clone(), lab.clone())
        assert l2.shape == (64, 64)
    assert any((ds.augment_pair(img.clone(), lab.clone())[1] == 0).any() for _ in range(40))


def test_elastic_deformation_is_bounded_and_smooth():
    from asympt.utils.augmentation import elastic_deformation
    H = W = 64
    yy, xx = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing='ij')
    img = torch.stack([xx, yy, xx])                              # pixel coordinates as the image
    lab = torch.zeros(H, W, dtype=torch.long)
    torch.manual_seed(0); random.seed(0)
    out, _ = elastic_deformation(img, lab, alpha=4.0, grid_size=6, p=1.0)
    disp = (out[:2] - img[:2])[:, 4:-4, 4:-4]                    # interior (border padding clamps)
    assert disp.abs().max() <= 4.0 * 1.3                         # bicubic overshoot only
    assert (disp[:, 1:, :] - disp[:, :-1, :]).abs().max() < 1.5  # neighbours move together (no tearing)


# ── EMA ──────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize('kind', ['constant', 'warmup', 'model'])
def test_ema_tracks_batchnorm_buffers(kind):
    from asympt.utils.ema import EMAModel
    from asympt.utils.finetune import ConstantEMA
    from asympt.utils.train_scratch import WarmupEMA
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4))
    ema = {'constant': lambda: ConstantEMA(net, decay=0.5), 'warmup': lambda: WarmupEMA(net, decay=0.5),
           'model': lambda: EMAModel(net, decay=0.5)}[kind]()
    shadow = ema.shadow_params if kind == 'model' else ema.shadow
    assert '1.running_mean' in shadow and '1.num_batches_tracked' in shadow
    rm0 = net[1].running_mean.clone()
    net.train(); net(torch.randn(8, 3, 8, 8) + 3.0)              # moves the running stats
    ema.update(net) if kind != 'model' else ema.update()
    assert not torch.equal(shadow['1.running_mean'], rm0)
    assert int(shadow['1.num_batches_tracked']) == 1
    live = net[1].running_mean.clone()
    ema.apply_shadow(net)
    assert torch.allclose(net[1].running_mean, shadow['1.running_mean'].to(live.dtype))
    ema.restore(net)
    assert torch.equal(net[1].running_mean, live)


def test_load_ema_checkpoint_applies_buffers(tmp_path):
    from asympt.utils.eval3d import load_ema_checkpoint
    from asympt.utils.finetune import ConstantEMA
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4))
    ema = ConstantEMA(net)
    ema.shadow['1.running_var'].fill_(7.0)
    torch.save({'model_state_dict': net.state_dict(), 'ema_state_dict': ema.state_dict()}, tmp_path / 'c.pth')
    fresh = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4))
    ck = load_ema_checkpoint(fresh, tmp_path / 'c.pth')
    assert ck['_ema_params_applied'] == 4 and ck['_ema_buffers_applied'] == 3
    assert torch.all(fresh[1].running_var == 7.0)


# ── losses ───────────────────────────────────────────────────────────────────
def test_weighted_dice_loss_is_a_weighted_mean():
    from asympt.utils.losses import DiceLoss
    target = torch.randint(0, 3, (2, 16, 16))
    perfect = torch.nn.functional.one_hot(target, 3).permute(0, 3, 1, 2).float() * 50
    w = torch.tensor([0.7, 2.0, 2.0])
    assert float(DiceLoss(3, weight=w)(perfect, target)) == pytest.approx(0.0, abs=1e-4)
    logits = torch.randn(2, 3, 16, 16)
    loss = float(DiceLoss(3, weight=w)(logits, target))
    assert 0.0 <= loss <= 1.0
    assert float(DiceLoss(3, weight=torch.ones(3))(logits, target)) == pytest.approx(float(DiceLoss(3)(logits, target)))


# ── CLI ──────────────────────────────────────────────────────────────────────
def test_yaml_does_not_override_explicit_cli(tmp_path):
    from train import get_args
    cfg = tmp_path / 'c.yaml'
    cfg.write_text('epochs: 10\nlr: 0.001\namp: false\n')
    args = get_args(['--config', str(cfg), '--epochs', '350', '--amp'])
    assert args.epochs == 350 and args.amp is True and args.lr == 0.001   # explicit wins, YAML fills the rest
    assert get_args(['--no-pretrained']).pretrained is False


# ── inference ────────────────────────────────────────────────────────────────
def test_inference_suffix_and_preprocess():
    from inference import Inferencer, file_suffix, file_stem
    assert file_suffix(Path('case0001.nii.gz')) == '.nii.gz' and file_stem(Path('case0001.nii.gz')) == 'case0001'
    assert file_suffix(Path('x.PNG')) == '.png'
    fake = SimpleNamespace(args=SimpleNamespace(img_size=32))
    fake._prep_slice = lambda im: Inferencer._prep_slice(fake, im)
    fake._to_gray = Inferencer._to_gray
    for img in (np.random.rand(40, 50), np.random.rand(40, 50, 4) * 255, np.random.rand(40, 50, 3)):
        t = Inferencer.preprocess(fake, img)
        assert t.shape == (1, 3, 32, 32) and abs(float(t.mean())) < 1e-4
