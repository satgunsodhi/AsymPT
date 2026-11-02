import math

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from asympt.utils.finetune import PROTECTED_CHECKPOINTS, _safe_save, finetune, make_scheduler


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
    tr = DataLoader(ds, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(42))
    va = DataLoader(ds, batch_size=4, shuffle=False)
    return tr, va


def test_finetune_runs_saves_and_resumes(tmp_path):
    torch.manual_seed(0)
    model = _Net()
    tr, va = _loaders()
    s = finetune(model, tr, va, _ce, torch.device('cpu'), out_dir=tmp_path, tag='toy',
                 epochs=6, lr=5e-2, val_every=2, patience=5, amp=False, log=lambda m: None)
    h = s['history']
    assert list(h['epoch']) == [0, 2, 4, 6]
    assert (tmp_path / 'toy_best.pth').exists() and (tmp_path / 'toy_last.pth').exists()
    assert (tmp_path / 'toy_log.csv').exists()
    assert s['best_dice'] >= s['epoch0_dice']
    best = torch.load(tmp_path / 'toy_best.pth', weights_only=False)
    assert best['epoch'] == s['best_epoch'] and 'shadow' in best['ema_state_dict']

    # Resume: a finished run must not train again, and must keep its history
    model2 = _Net()
    s2 = finetune(model2, tr, va, _ce, torch.device('cpu'), out_dir=tmp_path, tag='toy',
                  epochs=6, lr=5e-2, val_every=2, amp=False, log=lambda m: None)
    assert list(s2['history']['epoch']) == [0, 2, 4, 6]
    assert s2['best_dice'] == s['best_dice']


def test_resume_mid_run_continues(tmp_path):
    torch.manual_seed(0)
    tr, va = _loaders()
    finetune(_Net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path, tag='mid',
             epochs=2, lr=5e-2, val_every=2, amp=False, log=lambda m: None)
    # pretend the session died after epoch 2 of a 6-epoch run
    ck = torch.load(tmp_path / 'mid_last.pth', weights_only=False)
    assert ck['epoch'] == 2
    s = finetune(_Net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path, tag='mid',
                 epochs=6, lr=5e-2, val_every=2, amp=False, log=lambda m: None)
    assert list(s['history']['epoch']) == [0, 2, 4, 6]


def test_no_improvement_guard(tmp_path):
    tr, va = _loaders()
    s = finetune(_Net(), tr, va, _ce, torch.device('cpu'), out_dir=tmp_path, tag='flat',
                 epochs=40, lr=1e-12, eta_min=1e-13, val_every=2, patience=100,
                 no_improve_validations=3, amp=False, log=lambda m: None)
    assert s['no_improvement_over_epoch0']
    assert s['stop_reason'].startswith('no improvement')
    assert list(s['history']['epoch']) == [0, 2, 4, 6]


def test_protected_names_refused(tmp_path):
    for name in PROTECTED_CHECKPOINTS:
        with pytest.raises(RuntimeError):
            _safe_save({'x': 1}, tmp_path / name)


def test_schedule_shape():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([{'params': [p], 'lr': 1e-5}, {'params': [torch.nn.Parameter(torch.zeros(1))], 'lr': 1e-4}])
    sch = make_scheduler(opt, steps_per_epoch=10, epochs=50, warmup_epochs=2, floor_ratio=0.1)
    lrs = []
    for _ in range(500):
        lrs.append([g['lr'] for g in opt.param_groups])
        opt.step(); sch.step()
    assert lrs[0][1] == pytest.approx(1e-4 / 20)
    assert lrs[19][1] == pytest.approx(1e-4)       # end of 2-epoch warm-up = peak
    assert lrs[-1][1] == pytest.approx(1e-5, rel=1e-3)
    assert lrs[-1][0] == pytest.approx(1e-6, rel=1e-3)   # encoder floor scaled x0.1


def test_rng_state_restore_accepts_non_cpu_tensor_objects():
    """Regression: on Kaggle the resume checkpoint is loaded with map_location='cuda',
    which returns the torch RNG state on the GPU; _set_rng_state must move it to CPU."""
    from asympt.utils.finetune import _rng_state, _set_rng_state

    class _OnDevice(torch.Tensor):  # stand-in for a CUDA tensor: .cpu() is the only valid path
        pass

    s = _rng_state()
    expected = torch.rand(3)
    s['torch'] = s['torch'].as_subclass(_OnDevice)
    torch.rand(5)                      # advance the generator
    _set_rng_state(s)
    assert torch.equal(torch.rand(3), expected)
