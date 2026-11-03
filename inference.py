"""
AsymPT: Inference Script

Run inference on new images with a trained AsymPT model (single-pass, no TTA).

* 2D images (.png / .jpg / .bmp / .npy / .npz 'image'): one mask per image.
* 3D CT volumes (.nii / .nii.gz, or 3D .npy): every slice along the last axis
  is segmented; the mask is saved as a volume with the input's shape (and, for
  NIfTI, its affine). Raw CT is clipped to the training window [-125, 275] HU.
  Models trained on 3 adjacent slices (checkpoint config input='adj3') get the
  (z-1, z, z+1) stack, clamped at the volume ends.

Slices are used in the orientation stored in the file. The Synapse training
data (TransUNet .npz / .h5) was made from the raw NIfTI volumes; check that a
new volume's in-plane orientation matches those slices before trusting the masks.

Usage:
    python inference.py --checkpoint outputs/best_model.pth --image /path/to/image.nii.gz
    python inference.py --checkpoint outputs/best_model.pth --input_dir /path/to/images
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from asympt.models import AsymPT
from asympt.utils import visualize_segmentation
from asympt.utils.eval3d import load_ema_checkpoint, model_kwargs_from_checkpoint, native_index

# CT window of the Synapse preprocessing the model was trained on (TransUNet .npz / .h5)
HU_WINDOW = (-125.0, 275.0)
VOLUME_SUFFIXES = ('.nii', '.nii.gz')


def file_suffix(path: Path) -> str:
    """Lower-case suffix, treating '.nii.gz' as one suffix."""
    name = path.name.lower()
    return '.nii.gz' if name.endswith('.nii.gz') else path.suffix.lower()


def file_stem(path: Path) -> str:
    return path.name[:-len('.nii.gz')] if file_suffix(path) == '.nii.gz' else path.stem


def get_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='AsymPT Inference')

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--image', type=str, default=None,
                        help='Path to single image or volume file')
    parser.add_argument('--input_dir', type=str, default=None,
                        help='Directory containing images / volumes')
    parser.add_argument('--output_dir', type=str, default='./inference_results',
                        help='Output directory for predictions')
    parser.add_argument('--num_classes', type=int, default=9,
                        help='Number of segmentation classes (overridden by the checkpoint)')
    parser.add_argument('--img_size', type=int, default=224,
                        help='Model input size (overridden by the checkpoint)')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Slices per forward pass for volumes')
    parser.add_argument('--save_overlay', action='store_true',
                        help='Save overlay visualization (middle slice for volumes)')
    parser.add_argument('--save_mask', action=argparse.BooleanOptionalAction, default=True,
                        help='Save segmentation mask (--no-save_mask to disable)')
    parser.add_argument('--use_ema', action=argparse.BooleanOptionalAction, default=True,
                        help='Use the EMA shadow weights (--no-use_ema for raw weights)')

    return parser.parse_args()


class Inferencer:
    """
    AsymPT Inference class for running predictions on new images and volumes.
    """

    CLASS_NAMES = [
        'Background', 'Aorta', 'Gallbladder', 'L.Kidney',
        'R.Kidney', 'Liver', 'Pancreas', 'Spleen', 'Stomach'
    ]

    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Setup output directory
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load model
        self._load_model()

    def _load_model(self):
        """Load trained model (config from the checkpoint, EMA weights by default)."""
        print(f"\nLoading model from {self.args.checkpoint}...")

        # Own training checkpoint (history / RNG / config), so the full pickle is needed
        checkpoint = torch.load(self.args.checkpoint, map_location='cpu', weights_only=False)
        model_kw = model_kwargs_from_checkpoint(checkpoint)
        if model_kw['num_classes'] != self.args.num_classes:
            print(f"  Using num_classes={model_kw['num_classes']} from the checkpoint")
            self.args.num_classes = model_kw['num_classes']
        self.args.img_size = model_kw['img_size']

        self.model = AsymPT(pretrained=False, use_deep_supervision=False, **model_kw).to(self.device)
        if self.args.use_ema:
            n = load_ema_checkpoint(self.model, self.args.checkpoint, self.device)['_ema_params_applied']
            if n == 0:
                raise RuntimeError('--use_ema: the checkpoint has no EMA weights (pass --no-use_ema)')
        else:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        self.adjacent = (checkpoint.get('config') or {}).get('input') == 'adj3'

        print(f"  Model loaded successfully ({'EMA' if self.args.use_ema else 'raw'} weights, "
              f"input: {'3 adjacent slices' if self.adjacent else 'replicated slice'})")

    # ── preprocessing ────────────────────────────────────────────────────────
    def _prep_slice(self, image: np.ndarray) -> torch.Tensor:
        """One 2D slice -> [img_size, img_size], bilinear resize + z-score (as in training)."""
        t = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))[None, None]
        if t.shape[-2:] != (self.args.img_size, self.args.img_size):
            t = F.interpolate(t, size=(self.args.img_size, self.args.img_size),
                              mode='bilinear', align_corners=False)
        t = (t - t.mean()) / (t.std() + 1e-8)
        return t[0, 0]

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        """Colour image (H, W, 3|4) or (C, H, W) -> one grayscale channel."""
        image = np.asarray(image, dtype=np.float32)
        if image.ndim == 3:
            if image.shape[-1] in (3, 4) and image.shape[0] not in (1, 3, 4):
                image = image[..., :3].mean(axis=-1)
            else:
                image = image[:3].mean(axis=0)
        if image.ndim != 2:
            raise ValueError(f'expected a 2D slice, got shape {image.shape}')
        return image

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """Same preprocessing as training (asympt/datasets/slice_dataset.py): one grayscale
        slice, bilinear resize to img_size, z-score, replicated to 3 channels."""
        return self._prep_slice(self._to_gray(image))[None, None].repeat(1, 3, 1, 1)  # [1, 3, H, W]

    # ── loading ──────────────────────────────────────────────────────────────
    def load_image(self, path: str) -> Tuple[Optional[np.ndarray], Optional[object]]:
        """Load an image or volume. Returns (array, NIfTI image or None)."""
        path_obj = Path(path)
        suffix = file_suffix(path_obj)

        if suffix in VOLUME_SUFFIXES:
            try:
                import nibabel as nib
            except ImportError:
                print("Warning: nibabel not installed. Cannot load NIfTI files.")
                return None, None
            nifti = nib.load(str(path_obj))
            image = np.asarray(nifti.get_fdata(), dtype=np.float32)
            # Raw CT in HU: apply the training data's window
            return np.clip(image, *HU_WINDOW), nifti
        elif suffix in ['.png', '.jpg', '.jpeg', '.bmp']:
            return np.array(Image.open(path_obj)), None
        elif suffix == '.npy':
            return np.load(str(path_obj)), None
        elif suffix == '.npz':
            with np.load(str(path_obj)) as data:
                return data['image'], None
        print(f"Unsupported file format: {suffix}")
        return None, None

    # ── prediction ───────────────────────────────────────────────────────────
    def _forward(self, x: torch.Tensor, out_hw: Tuple[int, int]) -> np.ndarray:
        """[B, 3, h, w] -> argmax labels [B, H, W] at the input slice size (nearest)."""
        with torch.amp.autocast('cuda', enabled=self.device.type == 'cuda'):
            logits = self.model(x.to(self.device))['seg']
        pred = torch.argmax(logits, dim=1).to(torch.uint8).cpu().numpy()
        if tuple(pred.shape[-2:]) != tuple(out_hw):   # inverse of the training downsampling
            pred = pred[:, native_index(out_hw[0], pred.shape[1])][:, :, native_index(out_hw[1], pred.shape[2])]
        return np.ascontiguousarray(pred)

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> np.ndarray:
        """Single 2D image -> label map at the image's size (single pass, no TTA)."""
        gray = self._to_gray(image)
        return self._forward(self.preprocess(gray), gray.shape)[0]

    @torch.no_grad()
    def predict_volume(self, volume: np.ndarray) -> np.ndarray:
        """(H, W, Z) volume -> (H, W, Z) label volume, slice by slice along the last axis."""
        H, W, Z = volume.shape
        slices = [self._prep_slice(volume[:, :, z]) for z in range(Z)]
        out = np.zeros((H, W, Z), dtype=np.uint8)
        for z0 in range(0, Z, self.args.batch_size):
            zs = range(z0, min(Z, z0 + self.args.batch_size))
            if self.adjacent:
                x = torch.stack([torch.stack([slices[max(z - 1, 0)], slices[z], slices[min(z + 1, Z - 1)]])
                                 for z in zs])
            else:
                x = torch.stack([slices[z].expand(3, -1, -1) for z in zs])
            pred = self._forward(x, (H, W))
            for k, z in enumerate(zs):
                out[:, :, z] = pred[k]
        return out

    # ── saving ───────────────────────────────────────────────────────────────
    def save_results(self, image: np.ndarray, prediction: np.ndarray, output_name: str, nifti=None,
                     zhw: bool = False):
        """Save mask (.npy, plus .nii.gz for NIfTI input or .png for 2D) and overlay.

        Volumes arrive as (H, W, Z); zhw=True saves the .npy mask as (Z, H, W),
        the layout of the input file."""
        is_volume = prediction.ndim == 3
        if self.args.save_mask:
            np.save(str(self.output_dir / f'{output_name}_mask.npy'),
                    np.transpose(prediction, (2, 0, 1)) if zhw else prediction)
            if is_volume and nifti is not None:
                import nibabel as nib
                header = nifti.header.copy()
                header.set_data_dtype(np.uint8)
                nib.save(nib.Nifti1Image(prediction.astype(np.uint8), nifti.affine, header),
                         str(self.output_dir / f'{output_name}_mask.nii.gz'))
            elif not is_volume:
                mask_img = (prediction.astype(np.int32) * 255 // (self.args.num_classes - 1)).astype(np.uint8)
                Image.fromarray(mask_img).save(self.output_dir / f'{output_name}_mask.png')

        if self.args.save_overlay:
            if is_volume:
                z = prediction.shape[2] // 2
                image, prediction = image[:, :, z], prediction[:, :, z]
            fig = visualize_segmentation(
                image=torch.from_numpy(np.asarray(image, dtype=np.float32)),
                pred=torch.from_numpy(prediction.astype(np.int64)),
                target=None,
                class_names=self.CLASS_NAMES[:self.args.num_classes],
                save_path=str(self.output_dir / f'{output_name}_overlay.png'),
                show=False
            )
            if fig is not None:
                plt.close(fig)

    def run(self):
        """Run inference on images."""
        if self.args.image:
            image_paths = [Path(self.args.image)]
        elif self.args.input_dir:
            input_dir = Path(self.args.input_dir)
            extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.nii', '.nii.gz', '.npy', '.npz'}
            image_paths = sorted(p for p in input_dir.iterdir()
                                 if p.is_file() and file_suffix(p) in extensions)
        else:
            print("Error: Provide either --image or --input_dir")
            return

        print(f"\nProcessing {len(image_paths)} files...")

        for img_path in image_paths:
            print(f"  Processing: {img_path.name}")
            image, nifti = self.load_image(str(img_path))
            if image is None:
                continue

            if image.ndim == 3 and nifti is not None:
                prediction = self.predict_volume(image)                # NIfTI: (H, W, Z)
            elif image.ndim == 3 and image.shape[0] > 4 and image.shape[-1] > 4:
                # .npy / .npz volume in the repo's h5 layout (Z, H, W)
                image = np.transpose(image, (1, 2, 0))
                prediction = self.predict_volume(image)
                self.save_results(image, prediction, file_stem(img_path), zhw=True)
                continue
            else:
                prediction = self.predict(image)                       # 2D (grayscale or colour)
            self.save_results(image, prediction, file_stem(img_path), nifti)

        print(f"\nResults saved to {self.output_dir}")


def main():
    args = get_args()

    print("\n" + "="*60)
    print("AsymPT Inference")
    print("="*60)

    inferencer = Inferencer(args)
    inferencer.run()


if __name__ == '__main__':
    main()
