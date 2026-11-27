import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from asympt.datasets.slice_dataset import organ_weighted_sampler
from asympt.utils.train_scratch import WarmupEMA, soft_class_weights, train_scratch


class _Toy(Dataset):
    def __init__(self, n_cases=2, n_slices=4):
        g = torch.Generator().manual_seed(0)
        self.items = []
        for c in range(n_cases):
            for s in range(n_slices):
                lab = torch.zeros(16, 16, dtype=torch.long)
                lab[4:10, 4:10] = 1 + (c + s) % 8
                img = (lab.float() / 8).expand(3, 16, 16) + 0.1 * torch.randn(3, 16, 16, generator=g)
                self.items.append((img, lab, f'case{c:04d}', s))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, lab, c, s = self.items[i]
        return {'image': img, 'label': lab, 'case': c, 'slice': s}


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Conv2d(3, 8, 3, padding=1)
        self.head = torch.nn.Conv2d(8, 9, 1)

    def forward(self, x):
        return {'seg': self.head(torch.relu(self.encoder(x)))}


def _ce(out, y):
    return {'total': torch.nn.functional.cross_entropy(out['seg'], y)}


def _loaders():
    ds = _Toy()
    tr = DataLoader(ds, batch_size=3, shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(42))
    va = DataLoader(ds, batch_size=4, shuffle=False)
    return tr, va


def _net():
    torch.manual_seed(0)
    return _Net()


KW = dict(epochs=6, lr=5e-2, warmup_epochs=1, eta_min=5e-4, boundary_warmup=(1, 3),
          val_every=2, save_every=2, amp=False, log=lambda m: None)


def test_pause_resume_matches_uninterrupted(tmp_path):
    tr, va = _loaders()
    a = train_scratch(_net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path / 'a', tag='r', **KW)
    assert a['status'] == 'complete' and a['epoch'] == 6

    tr, va = _loaders()
    s1 = train_scratch(_net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path / 'b', tag='r',
                       max_epochs_this_session=1, **KW)
    assert s1['status'] == 'paused' and s1['epoch'] == 1          # paused off a save_every boundary
    s2 = train_scratch(_net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path / 'b', tag='r',
                       max_epochs_this_session=3, **KW)
    assert s2['status'] == 'paused' and s2['epoch'] == 4
    s3 = train_scratch(_net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path / 'b', tag='r', **KW)
    assert s3['status'] == 'complete' and s3['epoch'] == 6

    ka = torch.load(tmp_path / 'a' / 'r_last.pth', weights_only=False)
    kb = torch.load(tmp_path / 'b' / 'r_last.pth', weights_only=False)
    for k, v in ka['model_state_dict'].items():
        assert torch.equal(v, kb['model_state_dict'][k]), k
    for k, v in ka['ema_state_dict']['shadow'].items():
        assert torch.equal(v, kb['ema_state_dict']['shadow'][k]), k
    assert list(a['history']['train_loss']) == list(s3['history']['train_loss'])
    assert list(a['history']['epoch']) == list(range(1, 7))
    assert a['best_epoch'] == s3['best_epoch'] and a['final_heldout_dice'] == s3['final_heldout_dice']
    assert (tmp_path / 'b' / 'r_log.csv').exists()
    best = torch.load(tmp_path / 'b' / 'r_best.pth', weights_only=False)
    assert best['epoch'] == s3['best_epoch'] and 'shadow' in best['ema_state_dict']
    assert 'optimizer_state_dict' not in best          # best is a weights file, not a resume point


def _sampler_loaders():
    ds = _Toy()
    g = torch.Generator().manual_seed(42)
    sampler = organ_weighted_sampler([it[1] for it in ds.items], list(range(len(ds))),
                                     organ=2, factor=3.0, generator=g)
    tr = DataLoader(ds, batch_size=3, sampler=sampler, drop_last=True, generator=g)
    va = DataLoader(ds, batch_size=4, shuffle=False)
    return tr, va


def test_pause_resume_matches_uninterrupted_with_sampler(tmp_path):
    tr, va = _sampler_loaders()
    a = train_scratch(_net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path / 'a', tag='r', **KW)
    assert a['status'] == 'complete' and a['epoch'] == 6

    tr, va = _sampler_loaders()
    s1 = train_scratch(_net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path / 'b', tag='r',
                       max_epochs_this_session=1, **KW)
    assert s1['status'] == 'paused' and s1['epoch'] == 1
    tr, va = _sampler_loaders()                      # fresh process: new loader, same seed
    s2 = train_scratch(_net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path / 'b', tag='r',
                       max_epochs_this_session=3, **KW)
    assert s2['status'] == 'paused' and s2['epoch'] == 4
    tr, va = _sampler_loaders()
    s3 = train_scratch(_net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path / 'b', tag='r', **KW)
    assert s3['status'] == 'complete' and s3['epoch'] == 6

    ka = torch.load(tmp_path / 'a' / 'r_last.pth', weights_only=False)
    kb = torch.load(tmp_path / 'b' / 'r_last.pth', weights_only=False)
    for k, v in ka['model_state_dict'].items():
        assert torch.equal(v, kb['model_state_dict'][k]), k
    assert list(a['history']['train_loss']) == list(s3['history']['train_loss'])


def test_complete_run_is_not_trained_again(tmp_path):
    tr, va = _loaders()
    train_scratch(_net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path, tag='c', **KW)
    before = (tmp_path / 'c_last.pth').stat().st_mtime_ns
    s = train_scratch(_net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path, tag='c', **KW)
    assert s['status'] == 'complete' and s['epoch'] == 6
    assert (tmp_path / 'c_last.pth').stat().st_mtime_ns == before


def test_complete_run_returns_trained_weights(tmp_path):
    tr, va = _loaders()
    train_scratch(_net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path, tag='w', **KW)
    fresh = _net()
    train_scratch(fresh, tr, va, _ce, torch.device('cpu'), out_dir=tmp_path, tag='w', **KW)
    saved = torch.load(tmp_path / 'w_last.pth', weights_only=False)['model_state_dict']
    assert all(torch.equal(v, saved[k]) for k, v in fresh.state_dict().items())


def test_schedule_mismatch_refused(tmp_path):
    tr, va = _loaders()
    train_scratch(_net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path, tag='m',
                  max_epochs_this_session=2, **KW)
    with pytest.raises(RuntimeError, match='refusing to mix'):
        train_scratch(_net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path, tag='m',
                      **{**KW, 'epochs': 8})


def test_no_heldout_trains_full_schedule(tmp_path):
    tr, _ = _loaders()
    s = train_scratch(_net(), tr, None, _ce, torch.device('cpu'), out_dir=tmp_path, tag='f', **KW)
    assert s['status'] == 'complete' and s['best_path'] is None and s['final_heldout_dice'] is None
    assert not (tmp_path / 'f_best.pth').exists()
    ck = torch.load(tmp_path / 'f_last.pth', weights_only=False)
    assert ck['complete'] and ck['epoch'] == 6 and 'shadow' in ck['ema_state_dict']


def test_deadline_in_the_past_pauses_without_training(tmp_path):
    tr, va = _loaders()
    s = train_scratch(_net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path, tag='d',
                      deadline=0.0, **KW)
    assert s['status'] == 'paused' and s['epoch'] == 0
    assert not (tmp_path / 'd_last.pth').exists()


def test_deadline_uses_epoch_time_estimate(tmp_path):
    t = [0.0]

    def clock():           # every call advances 10 s: an epoch takes ~10-20 s of fake time
        t[0] += 10.0
        return t[0]

    tr, va = _loaders()
    s = train_scratch(_net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path, tag='t',
                      deadline=95.0, save_reserve_s=0.0, clock=clock, **KW)
    assert s['status'] == 'paused' and 1 <= s['epoch'] < 6
    assert (tmp_path / 't_last.pth').exists()


def test_abort_check_raises_and_saves(tmp_path):
    tr, va = _loaders()
    with pytest.raises(RuntimeError, match='looks broken'):
        train_scratch(_net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path, tag='x',
                      abort_check=(2, 101.0), **KW)
    assert torch.load(tmp_path / 'x_last.pth', weights_only=False)['epoch'] == 2


def test_warmup_ema_matches_baseline_formula():
    m = _Net()
    ema = WarmupEMA(m, decay=0.999)
    w0 = ema.shadow['head.weight'].clone()
    with torch.no_grad():
        m.head.weight.add_(1.0)
    ema.update(m)
    d = min(0.999, 2 / 11)
    assert torch.allclose(ema.shadow['head.weight'], d * w0 + (1 - d) * m.head.weight)
    ema.step_count = 5000        # (1+t)/(10+t) reaches 0.999 only at t = 8991
    assert ema.current_decay() == pytest.approx(5001 / 5010)
    ema.step_count = 9000
    assert ema.current_decay() == 0.999


def test_soft_class_weights_matches_baseline_loop():
    g = torch.Generator().manual_seed(1)
    labels = [torch.randint(0, 9, (16, 16), generator=g) * (torch.rand(16, 16, generator=g) > 0.6) for _ in range(5)]
    # the baseline notebook's loop
    counts = torch.zeros(9, dtype=torch.float64)
    for lab in labels:
        for c in range(9):
            counts[c] += (lab == c).sum().item()
    freq = counts / counts.sum()
    ref = torch.ones(9)
    for c in range(9):
        if freq[c] > 0:
            ref[c] = float(torch.sqrt(1.0 / (freq[c] * 9 + 1e-6)))
    ref = (ref / ref.mean()).clamp(0.7, 2.0)
    assert torch.allclose(soft_class_weights(labels, 9), ref)
