"""
AsymPT: Evaluation Script

Scores a trained checkpoint with the project's single evaluation protocol
(`asympt/utils/eval3d.py`):

* single-pass, unaugmented `model(x)` -> argmax (no test-time augmentation);
* slices stacked into one (Z, H, W) volume per case;
* per-case 3D Dice (%) and HD95 in voxels ("vox", not mm) for organs 1..8,
  both at the 224x224 model resolution and at the native label resolution
  (512x512, predictions upsampled with nearest neighbour as in TransUNet);
* headline = nanmean over all valid (case, organ) values, ± = std of the
  per-case means across cases (ddof=1).

Usage:
    python evaluate.py --checkpoint outputs/retrain/final18_last.pth --data_dir /path/to/synapse
    python evaluate.py --checkpoint best_model.pth --data_dir /path/to/synapse --input adj3 --post lcc
"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from asympt.models import AsymPT
from asympt.datasets.slice_dataset import SynapseSliceDataset, Adj3
from asympt.utils.eval3d import (POST_VARIANTS, TEST_CASES, ORGAN_NAMES, check_eval_loader,
                                 load_ema_checkpoint, load_native_labels, model_kwargs_from_checkpoint,
                                 per_case_frame, predict_cases, score, score_native, summary_row)

SPLIT_DIRS = {'test': 'test_vol_h5', 'train': 'train_npz'}


def get_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate AsymPT (per-case 3D Dice / HD95 vox, no TTA)')

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Synapse folder holding test_vol_h5/ and train_npz/ '
                             '(or the split folder itself)')
    parser.add_argument('--split', type=str, default='test', choices=list(SPLIT_DIRS),
                        help='Split to score (test = the 12 test volumes)')
    parser.add_argument('--output_dir', type=str, default='./eval_results',
                        help='Output directory for results')
    parser.add_argument('--input', type=str, default='auto', choices=['auto', 'rep', 'adj3'],
                        help="Model input: 'rep' (slice replicated to 3 channels), 'adj3' "
                             "(slices z-1, z, z+1); 'auto' reads it from the checkpoint (default rep)")
    parser.add_argument('--post', type=str, default='base', choices=list(POST_VARIANTS),
                        help='3D connected-component post-processing variant')
    parser.add_argument('--use_ema', action=argparse.BooleanOptionalAction, default=True,
                        help='Evaluate the EMA shadow weights (--no-use_ema for raw weights)')
    parser.add_argument('--batch_size', type=int, default=12,
                        help='Batch size for inference')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoader workers')
    parser.add_argument('--save_predictions', action='store_true',
                        help='Save predicted label volumes as <case>.npy (uint8, Z x 224 x 224)')

    return parser.parse_args()


class Evaluator:
    """Loads a checkpoint and scores one split with asympt.utils.eval3d."""

    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._load_model()
        self._init_dataset()

    def _load_model(self):
        """Build the model from the checkpoint's config and load (EMA) weights."""
        print(f"\nLoading model from {self.args.checkpoint}...")
        # Own training checkpoint (history / RNG / config), so the full pickle is needed
        ckpt = torch.load(self.args.checkpoint, map_location='cpu', weights_only=False)
        self.model_kw = model_kwargs_from_checkpoint(ckpt)
        self.model = AsymPT(pretrained=False, use_deep_supervision=False, **self.model_kw).to(self.device)

        if self.args.use_ema:
            ckpt = load_ema_checkpoint(self.model, self.args.checkpoint, self.device)
            n = ckpt['_ema_params_applied']
            if n == 0:
                raise RuntimeError('--use_ema: the checkpoint has no EMA weights '
                                   '(pass --no-use_ema to score the raw weights)')
            print(f"  Applied EMA weights ({n} parameters, {ckpt['_ema_buffers_applied']} BN buffers)")
        else:
            self.model.load_state_dict(ckpt['model_state_dict'])
            print("  Using raw (non-EMA) weights")
        self.model.eval()

        cfg_input = (ckpt.get('config') or {}).get('input')
        self.input_mode = self.args.input if self.args.input != 'auto' else (cfg_input or 'rep')
        self.checkpoint_epoch = ckpt.get('epoch')
        print(f"  Model: {self.model_kw} | input: {self.input_mode}"
              + (f" | epoch {self.checkpoint_epoch}" if self.checkpoint_epoch is not None else ''))

    def _init_dataset(self):
        """Load the split (RAM-cached, same preprocessing as training)."""
        split_dir = os.path.join(self.args.data_dir, SPLIT_DIRS[self.args.split])
        if not os.path.isdir(split_dir):
            split_dir = self.args.data_dir
        self.split_dir = split_dir
        self.dataset = SynapseSliceDataset(split_dir, img_size=self.model_kw['img_size'], augment=False)
        if not len(self.dataset):
            raise FileNotFoundError(f'No .h5 / .npz files in {split_dir}')
        cases = sorted(set(self.dataset.cases))
        if self.args.split == 'test' and cases != sorted(TEST_CASES):
            print(f"  Warning: test cases {cases} differ from the standard 12 {list(TEST_CASES)}")

        ds = Adj3(self.dataset) if self.input_mode == 'adj3' else self.dataset
        self.dataloader = DataLoader(ds, batch_size=self.args.batch_size, shuffle=False,
                                     num_workers=self.args.num_workers, pin_memory=True)
        check_eval_loader(self.dataloader)
        print(f"  {len(cases)} volumes / {len(self.dataset)} slices from {split_dir}")

    def evaluate(self) -> dict:
        """Predict every case, score it and write the CSVs. Returns {resolution: result}."""
        print("\nRunning evaluation (single-pass model(x), no TTA)...")
        P, G = predict_cases(self.model, self.dataloader, self.device)
        post = POST_VARIANTS[self.args.post]
        results = {f"{self.model_kw['img_size']}": score(P, G, post=post)}

        # Native label resolution (only volume files carry it; slice .npz are 2D)
        G_native = load_native_labels(self.split_dir, cases=P)
        if sorted(G_native) == sorted(P):
            results['native'] = score_native(P, G_native, post=post)
            del G_native

        labels = dict(Checkpoint=Path(self.args.checkpoint).name, Epoch=self.checkpoint_epoch,
                      Split=self.args.split, Input=self.input_mode, PostProcessing=self.args.post,
                      EMA=self.args.use_ema)
        pd.DataFrame([summary_row(res, Resolution=r, **labels) for r, res in results.items()]) \
            .to_csv(self.output_dir / 'summary.csv', index=False)
        for r, res in results.items():
            per_case_frame(res).to_csv(self.output_dir / f'per_case_{r}.csv', index=False)

        if self.args.save_predictions:
            pred_dir = self.output_dir / 'predictions'
            pred_dir.mkdir(exist_ok=True)
            for cid, vol in P.items():
                np.save(pred_dir / f'{cid}.npy', post(vol) if post is not None else vol)

        print(f"\nResults saved to {self.output_dir}")
        return results

    def print_results(self, results: dict):
        """Print evaluation results to console."""
        for r, res in results.items():
            name = 'native label resolution' if r == 'native' else f'{r}x{r}'
            print("\n" + "=" * 60)
            print(f"Evaluation Results at {name} ({len(res['case_ids'])} cases, post = {self.args.post})")
            print("=" * 60)
            print(f"  Dice: {res['dice']:.2f} ± {res['dice_std']:.2f} %")
            print(f"  HD95: {res['hd95']:.2f} ± {res['hd95_std']:.2f} (vox)")
            print("-" * 45)
            print(f"{'Organ':<14} {'Dice (%)':>10} {'HD95 (vox)':>12}")
            print("-" * 45)
            for organ, d, h in zip(ORGAN_NAMES, res['organ_dice'], res['organ_hd']):
                print(f"{organ:<14} {d:>10.2f} {h:>12.2f}")
            print("-" * 45)


def main():
    args = get_args()

    print("\n" + "=" * 60)
    print("AsymPT Evaluation")
    print("=" * 60)

    evaluator = Evaluator(args)
    results = evaluator.evaluate()
    evaluator.print_results(results)


if __name__ == '__main__':
    main()
