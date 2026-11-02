"""
AsymPT: from-scratch training in resumable, time-budgeted sessions.

Used by AsymPT_Workflow.ipynb. The recipe is the baseline v6 recipe
(AdamW, encoder LR x0.1, linear warm-up then cosine, EMA 0.999 with the
baseline's EMA warm-up, boundary-loss warm-up, AMP, grad-clip 1.0). Kaggle
sessions are capped at 12 h, so a run is split over sessions:

* `<tag>_last.pth` holds the full resume state (model, EMA, optimizer,
  scheduler, scaler, RNG, history). It is saved every `save_every` epochs,
  when the session deadline is near, and at the final epoch (`complete`).
* A finished run is never trained again; calling `train_scratch` returns its
  stored summary.
* Shuffling is re-seeded per epoch (seed + epoch), so a paused and resumed run
  sees the same batches as an uninterrupted one.

Held-out validation (optional) uses `utils.eval3d.score()` on held-out
training volumes only. The 12 test volumes are never touched here.
"""

import random
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Tuple

import numpy as np
import torch

from .finetune import (ConstantEMA, _rng_state, _safe_save, _set_rng_state, make_optimizer,
                       make_scheduler, validate_heldout)
from .losses import compute_boundary_warmup_scale

_HELD_KEYS = ('dice', 'dice_std', 'hd95', 'hd95_std', 'case_ids')


class WarmupEMA(ConstantEMA):
    """The baseline notebook EMA: decay_t = min(decay, (1 + t) / (10 + t)), t = update count.

    Parameters and BN buffers are both tracked (see ConstantEMA)."""

    def current_decay(self) -> float:
        return min(self.decay, (1 + self.step_count) / (10 + self.step_count))


def soft_class_weights(labels: Iterable[torch.Tensor], num_classes: int = 9,
                       lo: float = 0.7, hi: float = 2.0) -> torch.Tensor:
    """The baseline's soft sqrt inverse-frequency class weights, from the given label maps only."""
    counts = torch.zeros(num_classes, dtype=torch.float64)
    for lab in labels:
        counts += torch.bincount(lab.flatten().long(), minlength=num_classes)[:num_classes].double()
    freq = counts / counts.sum()
    w = torch.ones(num_classes, dtype=torch.float32)
    for c in range(num_classes):
        if freq[c] > 0:
            w[c] = float(torch.sqrt(1.0 / (freq[c] * num_classes + 1e-6)))
    w = w / w.mean()
    return w.clamp(min=lo, max=hi)


def _held_summary(held):
    return {k: held[k] for k in _HELD_KEYS} if held else None


def train_scratch(model, train_loader, val_loader, criterion, device, *,
                  out_dir, tag: str,
                  epochs: int = 150, lr: float = 3e-4, encoder_lr_scale: float = 0.1,
                  weight_decay: float = 1e-4, warmup_epochs: float = 15, eta_min: float = 1e-5,
                  ema_decay: float = 0.999, amp: bool = True, grad_clip: float = 1.0,
                  boundary_warmup: Tuple[int, int] = (10, 60),
                  val_every: int = 5, save_every: int = 5, seed: int = 42,
                  deadline: Optional[float] = None, save_reserve_s: float = 300.0,
                  max_epochs_this_session: Optional[int] = None,
                  abort_check: Optional[Tuple[int, float]] = None,
                  max_steps_per_epoch: Optional[int] = None,
                  upload_fn: Optional[Callable[[Path], None]] = None,
                  download_fn: Optional[Callable[[str, Path], bool]] = None,
                  extra_meta: Optional[Dict] = None,
                  log: Callable[[str], None] = print,
                  clock: Callable[[], float] = time.time) -> Dict:
    """Train `model` (freshly initialised) for `epochs`, resuming from `<tag>_last.pth`.

    Args:
        val_loader: held-out loader (unshuffled, with case/slice keys) or None.
            With a loader, `<tag>_best.pth` keeps the best held-out Dice; it is
            recorded for reference, training always runs the full schedule.
        deadline: wall-clock time (same units as `clock`) by which this session
            must have saved its state. Before each epoch, if the next epoch would
            not finish `save_reserve_s` before the deadline, the run saves and
            returns with status 'paused'.
        max_epochs_this_session: pause after this many epochs (tests / manual use).
        abort_check: (epoch, min_dice). At the first validation at or after
            `epoch`, raise if held-out Dice < min_dice (catches a broken run early).

    Returns a summary dict with 'status' ('complete' or 'paused'), 'epoch'
    (last finished epoch), 'history' (DataFrame), best / final held-out Dice.
    """
    import pandas as pd

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = out_dir / f'{tag}_last.pth', out_dir / f'{tag}_best.pth'
    log_path = out_dir / f'{tag}_log.csv'
    use_amp = bool(amp and device.type == 'cuda')
    steps_per_epoch = len(train_loader) if max_steps_per_epoch is None else min(len(train_loader), max_steps_per_epoch)
    base_loss = getattr(criterion, 'base_loss', criterion)

    optimizer = make_optimizer(model, lr, encoder_lr_scale, weight_decay)
    scheduler = make_scheduler(optimizer, steps_per_epoch, epochs, warmup_epochs, eta_min / lr)
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    ema = WarmupEMA(model, decay=ema_decay)

    cfg = dict(epochs=epochs, lr=lr, encoder_lr_scale=encoder_lr_scale, weight_decay=weight_decay,
               warmup_epochs=warmup_epochs, eta_min=eta_min, ema_decay=ema_decay, amp=use_amp,
               grad_clip=grad_clip, boundary_warmup=tuple(boundary_warmup), val_every=val_every,
               save_every=save_every, seed=seed, steps_per_epoch=steps_per_epoch,
               batch_size=getattr(train_loader, 'batch_size', None),
               has_heldout=val_loader is not None, **(extra_meta or {}))

    st = {'history': [], 'epoch': 0, 'best_dice': None, 'best_epoch': None,
          'last_held': None, 'complete': False, 'abort_checked': False}

    def _payload():
        return {
            'epoch': st['epoch'], 'tag': tag, 'complete': st['complete'],
            'model_state_dict': model.state_dict(),
            'ema_state_dict': ema.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
            'best_dice': st['best_dice'], 'best_epoch': st['best_epoch'],
            'heldout': st['last_held'], 'abort_checked': st['abort_checked'],
            'history': st['history'], 'rng_state': _rng_state(), 'config': cfg,
        }

    def _save_last():
        _safe_save(_payload(), last_path)
        pd.DataFrame(st['history']).to_csv(log_path, index=False)
        if upload_fn is not None:
            upload_fn(last_path)
            upload_fn(log_path)

    def _save_best():   # weights + EMA only (no optimizer / RNG): selection reference, not a resume point
        keep = ('epoch', 'tag', 'model_state_dict', 'ema_state_dict', 'best_dice', 'best_epoch', 'heldout', 'config')
        _safe_save({k: v for k, v in _payload().items() if k in keep}, best_path)
        if upload_fn is not None:
            upload_fn(best_path)

    def _summary(status):
        hist = pd.DataFrame(st['history'])
        final_dice = None
        if st['complete'] and len(hist) and 'heldout_dice' in hist and not pd.isna(hist['heldout_dice'].iloc[-1]):
            final_dice = float(hist['heldout_dice'].iloc[-1])
        return {'tag': tag, 'status': status, 'epoch': st['epoch'], 'epochs': epochs,
                'history': hist, 'best_dice': st['best_dice'], 'best_epoch': st['best_epoch'],
                'final_heldout_dice': final_dice, 'last_heldout': st['last_held'],
                'last_path': last_path, 'best_path': best_path if val_loader is not None else None,
                'log_path': log_path}

    # ── Resume (local first, then remote) ───────────────────────────────────
    if not last_path.exists() and download_fn is not None:
        try:
            if download_fn(last_path.name, last_path) and val_loader is not None and not best_path.exists():
                download_fn(best_path.name, best_path)
        except Exception as e:  # remote copy is optional
            log(f'  (no remote {last_path.name}: {e})')
    if last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if ck['config'].get('epochs') != epochs:
            raise RuntimeError(f'{last_path.name} was trained with epochs={ck["config"].get("epochs")}, '
                               f'not {epochs}; refusing to mix schedules')
        for k in ('history', 'epoch', 'best_dice', 'best_epoch', 'complete'):
            st[k] = ck[k]
        st['last_held'] = ck.get('heldout'); st['abort_checked'] = ck.get('abort_checked', False)
        if st['complete']:
            model.load_state_dict(ck['model_state_dict'])   # caller gets the trained weights
            pd.DataFrame(st['history']).to_csv(log_path, index=False)
            log(f'✓ {tag}: already complete ({epochs} epochs); not training again')
            return _summary('complete')
        model.load_state_dict(ck['model_state_dict'])
        ema.load_state_dict(ck['ema_state_dict'])
        optimizer.load_state_dict(ck['optimizer_state_dict'])
        scheduler.load_state_dict(ck['scheduler_state_dict'])
        if scaler is not None and ck.get('scaler_state_dict'):
            scaler.load_state_dict(ck['scaler_state_dict'])
        _set_rng_state(ck['rng_state'])
        log(f'↻ Resumed {tag} at epoch {st["epoch"]}/{epochs}')
    else:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    t_session = clock()
    durations = []
    for epoch in range(st['epoch'] + 1, epochs + 1):
        # ── Session budget: stop cleanly before the deadline ────────────────
        n_done = len(durations)
        pause = max_epochs_this_session is not None and n_done >= max_epochs_this_session
        if deadline is not None:
            # First epoch of a resumed session: use the durations logged in earlier sessions
            recent = durations[-3:] or [h['epoch_s'] for h in st['history'][-3:] if h.get('epoch_s')]
            est = 1.15 * max(recent) if recent else 0.0
            pause = pause or clock() + est + save_reserve_s > deadline
        if pause:
            if n_done:
                _save_last()
                log(f'⏸ {tag}: paused after epoch {st["epoch"]}/{epochs} (session budget). '
                    f'Run the notebook again to continue.')
            else:
                log(f'⏸ {tag}: not trained this session (session budget used); at epoch {st["epoch"]}/{epochs}.')
            return _summary('paused')

        if epoch == 1:
            log(f'▶ {tag}: starting from scratch ({epochs} epochs, {steps_per_epoch} steps/epoch)')
        t0 = clock()
        bdy = compute_boundary_warmup_scale(epoch, *boundary_warmup)
        if hasattr(base_loss, 'set_boundary_scale'):
            base_loss.set_boundary_scale(bdy)
        model.train()
        gen = getattr(train_loader, 'generator', None)
        if gen is not None:
            gen.manual_seed(seed + epoch)  # resume-stable shuffling and worker seeds
        loss_acc, loss_n = 0.0, 0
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

        row = {'epoch': epoch, 'train_loss': round(loss_acc / max(1, loss_n), 4),
               'lr': optimizer.param_groups[1]['lr'], 'boundary_scale': round(bdy, 3),
               'heldout_dice': np.nan, 'heldout_dice_std': np.nan,
               'heldout_hd95_vox': np.nan, 'heldout_hd95_std_vox': np.nan, 'best': False}
        improved = False
        if val_loader is not None and (epoch % val_every == 0 or epoch == epochs):
            held = validate_heldout(model, ema, val_loader, device)
            st['last_held'] = _held_summary(held)
            improved = st['best_dice'] is None or held['dice'] > st['best_dice']
            if improved:
                st['best_dice'], st['best_epoch'] = held['dice'], epoch
            row.update(heldout_dice=round(held['dice'], 2), heldout_dice_std=round(held['dice_std'], 2),
                       heldout_hd95_vox=round(held['hd95'], 2), heldout_hd95_std_vox=round(held['hd95_std'], 2),
                       best=improved)
        st['epoch'] = epoch
        st['complete'] = epoch == epochs
        durations.append(clock() - t0)
        row['epoch_s'] = round(durations[-1], 1)
        row['session_min'] = round((clock() - t_session) / 60, 1)
        st['history'].append(row)

        msg = f'[{tag}] epoch {epoch:3d}/{epochs} | loss {row["train_loss"]:.4f} | lr {row["lr"]:.2e} | bdy {bdy:.2f}'
        if not np.isnan(row['heldout_dice']):
            msg += (f' | held-out Dice {row["heldout_dice"]:.2f} ± {row["heldout_dice_std"]:.2f}'
                    f' | HD95 {row["heldout_hd95_vox"]:.2f} (vox)' + ('  ★' if improved else ''))
        log(msg + f' | {row["epoch_s"]:.0f}s')

        if improved:
            _save_best()
        if (abort_check is not None and not st['abort_checked'] and not np.isnan(row['heldout_dice'])
                and epoch >= abort_check[0]):
            st['abort_checked'] = True
            if row['heldout_dice'] < abort_check[1]:
                _save_last()
                raise RuntimeError(f'STOP ({tag}): held-out Dice {row["heldout_dice"]:.2f} < {abort_check[1]} '
                                   f'at epoch {epoch}; the run looks broken. Review before spending more GPU time.')
        if epoch % save_every == 0 or st['complete']:
            _save_last()

    log(f'✓ {tag}: complete ({epochs} epochs)')
    return _summary('complete')
