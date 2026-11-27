import numpy as np
import pytest
import torch

from asympt.datasets.slice_dataset import (Adj3, SynapseSliceDataset, case_to_indices,
                                    pick_val_cases, run_adj3_checks, organ_weighted_sampler)


@pytest.fixture(scope='module')
def tiny_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp('train_npz')
    rng = np.random.default_rng(0)
    for case in ('case0005', 'case0006', 'case0007', 'case0009'):
        for s in range(7):
            img = rng.random((48, 48)).astype(np.float32) + s
            lab = np.zeros((48, 48), dtype=np.float32)
            for o in (2, 3, 4, 6):
                if not (case == 'case0006' and o == 2):  # case0006 lacks gallbladder
                    lab[o * 4:o * 4 + 3, 5:9] = o
            np.savez(d / f'{case}_slice{s:03d}.npz', image=img, label=lab)
    return str(d)


@pytest.fixture(scope='module')
def bases(tiny_dir):
    aug = SynapseSliceDataset(tiny_dir, img_size=32, augment=True, show_progress=False)
    return aug, aug.without_augmentation()


def test_without_augmentation_shares_tensors(bases):
    aug, plain = bases
    assert aug.augment and not plain.augment
    assert plain.images is aug.images


def test_adj3_checks_pass(bases):
    aug, plain = bases
    rows = run_adj3_checks(aug, plain, list(range(len(plain))))
    assert all(ok for _, ok, _ in rows) and len(rows) == 5


def test_adj3_channels_and_edges(bases):
    _, plain = bases
    idx = case_to_indices(plain)['case0007']
    adj = Adj3(plain, idx)
    first, mid, last = adj[0], adj[3], adj[6]
    assert torch.equal(first['image'][0], first['image'][1])   # clamped at z=0
    assert torch.equal(last['image'][2], last['image'][1])     # clamped at z=end
    assert torch.equal(mid['image'][0], plain.images[idx[2]][0])
    assert torch.equal(mid['image'][2], plain.images[idx[4]][0])
    assert mid['case'] == 'case0007' and mid['slice'] == 3


def test_adj3_shared_spatial_transform(bases):
    """Every channel must receive the same geometric transform."""
    aug, _ = bases
    idx = case_to_indices(aug)['case0005']
    adj = Adj3(aug, idx)
    for s in range(20):
        import random
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        a = adj[3]
        for ch, src in ((0, idx[2]), (2, idx[4])):
            random.seed(s); np.random.seed(s); torch.manual_seed(s)
            b = aug.augment_pair(aug.images[src].clone(), aug.labels[src].clone())[0]
            # noise is per channel, so compare channel ch with channel ch
            assert (a['image'][ch] - b[ch]).abs().max() < 1e-4


def test_pick_val_cases_redraws_on_missing_organ(bases):
    _, plain = bases
    cases, seed_used, presence, attempts = pick_val_cases(plain, n=2, seed=42)
    assert 'case0006' not in cases
    assert all(presence[c][o] > 0 for c in cases for o in (2, 3, 4, 6))
    assert attempts[-1][0] == seed_used and attempts[-1][2]


def test_mirror_flips_off_never_mirrors(tiny_dir):
    # A chiral marker (an L shape) is only ever rotated, never reflected, when mirror_flips=False.
    ds = SynapseSliceDataset(tiny_dir, img_size=32, augment=True, advanced_augment=False,
                             show_progress=False, mirror_flips=False)
    lab = torch.zeros(32, 32, dtype=torch.long)
    lab[4:12, 4] = 1; lab[11, 4:9] = 1
    rotations = {tuple(torch.rot90(lab, k, dims=[0, 1]).flatten().tolist()) for k in range(4)}
    img = torch.zeros(3, 32, 32)
    import random
    random.seed(0)
    for _ in range(200):
        _, out = ds.augment_pair(img.clone(), lab.clone())
        assert tuple(out.flatten().tolist()) in rotations
    ds_on = SynapseSliceDataset(tiny_dir, img_size=32, augment=True, advanced_augment=False,
                                show_progress=False)
    assert ds_on.mirror_flips and ds_on.without_augmentation().mirror_flips
    random.seed(0)
    seen = {tuple(ds_on.augment_pair(img.clone(), lab.clone())[1].flatten().tolist()) for _ in range(200)}
    assert seen - rotations, 'default augmentation should still mirror'


def _upright_ds(tiny_dir, **kw):
    return SynapseSliceDataset(tiny_dir, img_size=32, augment=True, advanced_augment=False,
                               show_progress=False, mirror_flips=False, rot90=False, **kw)


def test_rot90_off_keeps_slices_upright(tiny_dir):
    # No flips, no rotations, no spatial advanced augmentation: the label must come back unchanged.
    ds = _upright_ds(tiny_dir)
    assert not ds.rot90 and not ds.without_augmentation().rot90
    lab = torch.zeros(32, 32, dtype=torch.long)
    lab[4:12, 4] = 1; lab[11, 4:9] = 1
    import random
    random.seed(0)
    for _ in range(100):
        _, out = ds.augment_pair(torch.zeros(3, 32, 32), lab.clone())
        assert torch.equal(out, lab)


def test_small_rotation_stays_small(tiny_dir):
    # A bar pointing up: small rotations tilt it by at most 20 degrees, never by 90.
    ds = _upright_ds(tiny_dir, small_rotation_deg=20.0)
    lab = torch.zeros(32, 32, dtype=torch.long)
    lab[4:28, 15:17] = 5
    import random
    random.seed(0)
    n_rotated = 0
    for _ in range(200):
        img_out, out = ds.augment_pair(torch.rand(3, 32, 32), lab.clone())
        assert out.dtype == torch.long and set(out.unique().tolist()) <= {0, 5}
        assert img_out.shape == (3, 32, 32) and torch.isfinite(img_out).all()
        ys, xs = torch.nonzero(out == 5, as_tuple=True)
        y, x = ys.float() - ys.float().mean(), xs.float() - xs.float().mean()
        tilt = 0.5 * torch.rad2deg(torch.atan2(2 * (x * y).mean(), (y * y).mean() - (x * x).mean())).abs()
        assert tilt < 22.0, f'bar tilted by {tilt:.1f} degrees'
        n_rotated += not torch.equal(out, lab)
    assert 60 < n_rotated < 140, 'small rotation should apply to about half the samples'


def test_rotation_defaults_reproduce_v3(tiny_dir):
    ds = SynapseSliceDataset(tiny_dir, img_size=32, augment=True, show_progress=False)
    assert ds.rot90 and ds.small_rotation_deg == 0.0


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
