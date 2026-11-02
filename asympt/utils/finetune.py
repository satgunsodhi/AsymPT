"""
AsymPT: short fine-tuning run with held-out (per-volume) model selection.

Selection, early stopping and every logged validation number use
`utils.eval3d.score()` on the held-out training volumes only. The 12 test
volumes are never touched here.
"""

import math
import random
import time
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import torch

from .ema import ema_tensors
from .eval3d import predict_cases, score

# Checkpoints that must never be written by this module.
PROTECTED_CHECKPOINTS = ('best_model_epoch_214.pth', 'checkpoint_epoch_350.pth')


class ConstantEMA:
    """EMA of parameters and BN buffers with a constant decay (no warm-up).

    Initialised from the model's current state (here: the loaded EMA weights
    of the baseline), so the shadow starts there and moves away from it at
    rate (1 - decay) per step. Floating-point tensors are averaged in fp32;
    integer buffers (num_batches_tracked) are copied. Storage layout: 'shadow'.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.step_count = 0
        self.shadow = {k: (v.detach().clone().float() if v.is_floating_point() else v.detach().clone())
                       for k, v in ema_tensors(model)}
        self.backup = {}

    def current_decay(self) -> float:
        return self.decay

    @torch.no_grad()
    def update(self, model):
        self.step_count += 1
        d = self.current_decay()
        for name, t in ema_tensors(model):
            s = self.shadow.get(name)
            if s is None:
                continue
            if s.is_floating_point():
                s.mul_(d).add_(t.detach().float(), alpha=1 - d)
            else:
                s.copy_(t.detach())

    def apply_shadow(self, model):
        self.backup = {}
        for name, t in ema_tensors(model):
            if name in self.shadow:
                self.backup[name] = t.data.clone()
                t.data.copy_(self.shadow[name].to(device=t.device, dtype=t.dtype))

    def restore(self, model):
        for name, t in ema_tensors(model):
            if name in self.backup:
                t.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self):
        return {'shadow': self.shadow, 'step_count': self.step_count, 'decay': self.decay}

    def load_state_dict(self, state):
        self.shadow = state['shadow']
        self.step_count = state['step_count']
        self.decay = state.get('decay', self.decay)


def make_optimizer(model, lr: float, encoder_lr_scale: float, weight_decay: float):
    """AdamW with the same encoder / non-encoder split as the baseline run."""
    enc, other = [], []
    for name, p in model.named_parameters():
        (enc if 'encoder' in name else other).append(p)
    return torch.optim.AdamW([
        {'params': enc, 'lr': lr * encoder_lr_scale},
        {'params': other, 'lr': lr},
    ], weight_decay=weight_decay)


def make_scheduler(optimizer, steps_per_epoch: int, epochs: int, warmup_epochs: float, floor_ratio: float):
    """Per-step factor: linear warm-up to 1, then cosine to `floor_ratio`.

    The factor multiplies each group's peak LR, so the non-encoder group goes
    1e-4 -> 1e-5 and the encoder group (x0.1) goes 1e-5 -> 1e-6.
    """
    total = max(1, int(epochs * steps_per_epoch))
    warm = max(1, int(round(warmup_epochs * steps_per_epoch)))

    def factor(step):
        if step < warm:
            return (step + 1) / warm
        t = min(1.0, (step - warm) / max(1, total - warm))
        return floor_ratio + (1 - floor_ratio) * 0.5 * (1 + math.cos(math.pi * t))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _rng_state():
    s = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()}
    if torch.cuda.is_available():
        s['cuda'] = torch.cuda.get_rng_state_all()
    return s


def _set_rng_state(s):
    # RNG states must be CPU ByteTensors; a checkpoint loaded with
    # map_location='cuda' returns them on the GPU, so move them back.
    random.setstate(s['python']); np.random.set_state(s['numpy'])
    torch.set_rng_state(s['torch'].cpu())
    if 'cuda' in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in s['cuda']])


def _safe_save(obj, path: Path):
    if path.name in PROTECTED_CHECKPOINTS:
        raise RuntimeError(f'Refusing to overwrite protected checkpoint {path.name}')
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


@torch.no_grad()
def validate_heldout(model, ema: Optional[ConstantEMA], loader, device) -> Dict:
    """score() on the held-out volumes using EMA weights."""
    if ema is not None:
        ema.apply_shadow(model)
    try:
        P, G = predict_cases(model, loader, device)
        return score(P, G)
    finally:
        if ema is not None:
            ema.restore(model)


def finetune(model, train_loader, val_loader, criterion, device, *,
             out_dir, tag: str,
             epochs: int = 50, lr: float = 1e-4, encoder_lr_scale: float = 0.1,
             weight_decay: float = 1e-4, warmup_epochs: float = 2, eta_min: float = 1e-5,
             ema_decay: float = 0.999, amp: bool = True, grad_clip: float = 1.0,
             val_every: int = 2, patience: int = 5, no_improve_validations: int = 10,
             seed: int = 42, max_steps_per_epoch: Optional[int] = None,
             upload_fn: Optional[Callable[[Path], None]] = None,
             download_fn: Optional[Callable[[str, Path], bool]] = None,
             extra_meta: Optional[Dict] = None,
             log: Callable[[str], None] = print) -> Dict:
    """Fine-tune `model` (already initialised) and select on held-out Dice.

    Files written (never the protected baseline names):
        <out_dir>/<tag>_best.pth   best held-out Dice (incl. epoch 0 = init)
        <out_dir>/<tag>_last.pth   full resume state, saved at every validation
        <out_dir>/<tag>_log.csv    one row per validation

    Returns a summary dict (history, best/epoch-0 Dice, stop reason, flags).
    """
    import pandas as pd

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = out_dir / f'{tag}_best.pth', out_dir / f'{tag}_last.pth'
    log_path = out_dir / f'{tag}_log.csv'
    use_amp = bool(amp and device.type == 'cuda')
    steps_per_epoch = len(train_loader) if max_steps_per_epoch is None else min(len(train_loader), max_steps_per_epoch)

    # Boundary loss at full weight from the first step (no warm-up restart).
    base_loss = getattr(criterion, 'base_loss', criterion)
    if hasattr(base_loss, 'set_boundary_scale'):
        base_loss.set_boundary_scale(1.0)

    optimizer = make_optimizer(model, lr, encoder_lr_scale, weight_decay)
    scheduler = make_scheduler(optimizer, steps_per_epoch, epochs, warmup_epochs, eta_min / lr)
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    ema = ConstantEMA(model, decay=ema_decay)

    cfg = dict(epochs=epochs, lr=lr, encoder_lr_scale=encoder_lr_scale, weight_decay=weight_decay,
               warmup_epochs=warmup_epochs, eta_min=eta_min, ema_decay=ema_decay, amp=use_amp,
               grad_clip=grad_clip, val_every=val_every, patience=patience, seed=seed,
               batch_size=getattr(train_loader, 'batch_size', None), **(extra_meta or {}))

    history, start_epoch = [], 1
    best_dice, best_epoch, epoch0_dice, patience_counter = -1.0, -1, None, 0

    def _payload(epoch, held):
        return {
            'epoch': epoch, 'tag': tag,
            'model_state_dict': model.state_dict(),
            'ema_state_dict': ema.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
            'best_dice': best_dice, 'best_epoch': best_epoch, 'epoch0_dice': epoch0_dice,
            'patience_counter': patience_counter, 'history': history,
            'heldout': {k: held[k] for k in ('dice', 'dice_std', 'hd95', 'hd95_std', 'case_ids')} if held else None,
            'rng_state': _rng_state(), 'config': cfg,
        }

    def _save_best(epoch, held):
        _safe_save(_payload(epoch, held), best_path)
        if upload_fn is not None:
            upload_fn(best_path)

    def _save_last(epoch, held):
        _safe_save(_payload(epoch, held), last_path)
        pd.DataFrame(history).to_csv(log_path, index=False)
        if upload_fn is not None:
            upload_fn(last_path)
            upload_fn(log_path)

    # ── Resume (local first, then remote) ───────────────────────────────────
    if not last_path.exists() and download_fn is not None:
        try:
            download_fn(last_path.name, last_path)
            if not best_path.exists():
                download_fn(best_path.name, best_path)
        except Exception as e:  # remote copy is optional
            log(f'  (no remote {last_path.name}: {e})')
    if last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck['model_state_dict'])
        ema.load_state_dict(ck['ema_state_dict'])
        optimizer.load_state_dict(ck['optimizer_state_dict'])
        scheduler.load_state_dict(ck['scheduler_state_dict'])
        if scaler is not None and ck.get('scaler_state_dict'):
            scaler.load_state_dict(ck['scaler_state_dict'])
        history = ck['history']; best_dice = ck['best_dice']; best_epoch = ck['best_epoch']
        epoch0_dice = ck['epoch0_dice']; patience_counter = ck['patience_counter']
        _set_rng_state(ck['rng_state'])
        start_epoch = ck['epoch'] + 1
        log(f'↻ Resumed {tag} from {last_path.name} at epoch {ck["epoch"]} '
            f'(best held-out Dice {best_dice:.2f} @ epoch {best_epoch})')
    else:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        held = validate_heldout(model, ema, val_loader, device)
        epoch0_dice = best_dice = held['dice']; best_epoch = 0
        history.append({'epoch': 0, 'train_loss': np.nan, 'heldout_dice': round(held['dice'], 2),
                        'heldout_dice_std': round(held['dice_std'], 2), 'heldout_hd95_vox': round(held['hd95'], 2),
                        'heldout_hd95_std_vox': round(held['hd95_std'], 2),
                        'lr': optimizer.param_groups[1]['lr'], 'best': True, 'minutes': 0.0})
        log(f'[{tag}] epoch   0 | held-out Dice {held["dice"]:.2f} ± {held["dice_std"]:.2f} | '
            f'HD95 {held["hd95"]:.2f} ± {held["hd95_std"]:.2f} (vox)  <- before fine-tuning')
        _save_best(0, held)
        _save_last(0, held)

    stop_reason = 'max_epochs'
    n_val = sum(1 for h in history if h['epoch'] > 0)
    if history and history[-1].get('stop_reason'):
        stop_reason = history[-1]['stop_reason']
        start_epoch = epochs + 1  # run already finished
    t0 = time.time()
    loss_acc, loss_n = 0.0, 0

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        gen = getattr(train_loader, 'generator', None)
        if gen is not None:
            gen.manual_seed(seed + epoch)  # resume-stable shuffling
        for step, batch in enumerate(train_loader):
            if max_steps_per_epoch is not None and step >= max_steps_per_epoch:
                break
            x = batch['image'].to(device, non_blocking=True)
            y = batch['label'].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)
                loss = loss['total'] if isinstance(loss, dict) else loss
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                stepped = scaler.get_scale() >= scale_before   # step skipped on inf/NaN grads
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                stepped = True
            scheduler.step()
            if stepped:
                ema.update(model)
            loss_acc += float(loss.detach()); loss_n += 1

        if epoch % val_every != 0 and epoch != epochs:
            continue

        held = validate_heldout(model, ema, val_loader, device)
        n_val += 1
        improved = held['dice'] > best_dice
        if improved:
            best_dice, best_epoch, patience_counter = held['dice'], epoch, 0
        else:
            patience_counter += 1
        history.append({'epoch': epoch, 'train_loss': round(loss_acc / max(1, loss_n), 4),
                        'heldout_dice': round(held['dice'], 2), 'heldout_dice_std': round(held['dice_std'], 2),
                        'heldout_hd95_vox': round(held['hd95'], 2), 'heldout_hd95_std_vox': round(held['hd95_std'], 2),
                        'lr': optimizer.param_groups[1]['lr'], 'best': improved,
                        'minutes': round((time.time() - t0) / 60, 1)})
        loss_acc, loss_n = 0.0, 0
        log(f'[{tag}] epoch {epoch:3d} | train loss {history[-1]["train_loss"]:.4f} | '
            f'held-out Dice {held["dice"]:.2f} ± {held["dice_std"]:.2f} | HD95 {held["hd95"]:.2f} ± '
            f'{held["hd95_std"]:.2f} (vox) | lr {history[-1]["lr"]:.2e}' + ('  ★ best' if improved else ''))

        if improved:
            _save_best(epoch, held)
        if patience_counter >= patience:
            stop_reason = f'early_stop (patience {patience} validations)'
        elif n_val >= no_improve_validations and best_dice <= epoch0_dice:
            stop_reason = f'no improvement over epoch 0 in {n_val} validations'
        if stop_reason != 'max_epochs':
            history[-1]['stop_reason'] = stop_reason
        _save_last(epoch, held)
        if stop_reason != 'max_epochs':
            log(f'[{tag}] stopping: {stop_reason}')
            break

    no_improvement = best_dice <= epoch0_dice
    summary = {
        'tag': tag, 'history': pd.DataFrame(history), 'epoch0_dice': epoch0_dice,
        'best_dice': best_dice, 'best_epoch': best_epoch, 'stop_reason': stop_reason,
        'no_improvement_over_epoch0': no_improvement,
        'best_path': best_path, 'last_path': last_path, 'log_path': log_path,
    }
    log(f'[{tag}] done: epoch-0 held-out Dice {epoch0_dice:.2f} -> best {best_dice:.2f} '
        f'@ epoch {best_epoch} ({stop_reason})')
    if no_improvement:
        log(f'[{tag}] ⚠ held-out Dice never rose above its epoch-0 value. STOP and review before Task 5.')
    return summary
