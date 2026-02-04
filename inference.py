"""
AsymPT: Inference Script

Run inference on new images with a trained AsymPT model.

Usage:
    python inference.py --checkpoint outputs/best_model.pth --image /path/to/image.nii.gz
    python inference.py --checkpoint outputs/best_model.pth --input_dir /path/to/images
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.cuda.amp import autocast
from PIL import Image
import matplotlib.pyplot as plt

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import AsymPT
from utils import visualize_segmentation


def get_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='AsymPT Inference')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--image', type=str, default=None,
                        help='Path to single image file')
    parser.add_argument('--input_dir', type=str, default=None,
                        help='Directory containing images')
    parser.add_argument('--output_dir', type=str, default='./inference_results',
                        help='Output directory for predictions')
    parser.add_argument('--num_classes', type=int, default=9,
                        help='Number of segmentation classes')
    parser.add_argument('--img_size', type=int, default=224,
                        help='Input image size')
    parser.add_argument('--save_overlay', action='store_true',
                        help='Save overlay visualization')
    parser.add_argument('--save_mask', action='store_true', default=True,
                        help='Save segmentation mask')
    
    return parser.parse_args()


class Inferencer:
    """
    AsymPT Inference class for running predictions on new images.
    """
    
    CLASS_NAMES = [
        'Background', 'Spleen', 'R.Kidney', 'L.Kidney',
        'Gallbladder', 'Esophagus', 'Liver', 'Stomach', 'Aorta'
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
        """Load trained model."""
        print(f"\nLoading model from {self.args.checkpoint}...")
        
        checkpoint = torch.load(self.args.checkpoint, map_location=self.device)
        
        # Initialize model
        self.model = AsymPT(
            num_classes=self.args.num_classes,
            pretrained=False,
            use_deep_supervision=False
        )
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print("  Model loaded successfully")
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """Preprocess image for model input."""
        # Handle different input formats
        if image.ndim == 2:
            image = image[np.newaxis, ...]  # Add channel
        
        if image.shape[0] not in [1, 3]:
            # Assume HWC format
            image = np.transpose(image, (2, 0, 1))
        
        # Resize if needed
        if image.shape[-2:] != (self.args.img_size, self.args.img_size):
            from scipy.ndimage import zoom
            
            c, h, w = image.shape
            zoom_h = self.args.img_size / h
            zoom_w = self.args.img_size / w
            image = zoom(image, (1, zoom_h, zoom_w), order=1)  # type: ignore
        
        # Normalize
        image = image.astype(np.float32)
        image = (image - image.mean()) / (image.std() + 1e-8)
        
        # Expand to 3 channels if grayscale
        if image.shape[0] == 1:
            image = np.repeat(image, 3, axis=0)
        
        # Convert to tensor
        tensor = torch.from_numpy(image).unsqueeze(0)  # Add batch dim
        
        return tensor
    
    def load_image(self, path: str) -> Optional[np.ndarray]:
        """Load image from various formats."""
        path_obj = Path(path)

        if path_obj.suffix in ['.nii', '.nii.gz']:
            # NIfTI format (medical images)
            try:
                import nibabel as nib
                nifti = nib.load(str(path_obj))  # type: ignore
                image = nifti.get_fdata()  # type: ignore
                
                # Take middle slice if 3D
                if image.ndim == 3:
                    mid_slice = image.shape[2] // 2
                    image = image[:, :, mid_slice]
                
                return image
            except ImportError:
                print("Warning: nibabel not installed. Cannot load NIfTI files.")
                return None
        
        elif path_obj.suffix in ['.png', '.jpg', '.jpeg', '.bmp']:
            # Standard image formats
            image = np.array(Image.open(path_obj))
            return image
        
        elif path_obj.suffix == '.npy':
            # NumPy array
            return np.load(str(path_obj))
        
        elif path_obj.suffix == '.npz':
            # NumPy archive (with 'image' key)
            data = np.load(str(path_obj))
            return data['image']
        
        else:
            print(f"Unsupported file format: {path_obj.suffix}")
            return None
    
    @torch.no_grad()
    def predict(self, image: np.ndarray) -> np.ndarray:
        """Run inference on a single image."""
        # Preprocess
        input_tensor = self.preprocess(image).to(self.device)
        
        # Forward pass
        with autocast():
            outputs = self.model(input_tensor)
        
        # Get prediction
        pred = torch.argmax(outputs['seg'], dim=1)
        pred = pred.squeeze(0).cpu().numpy()
        
        return pred
    
    def save_results(
        self,
        image: np.ndarray,
        prediction: np.ndarray,
        output_name: str
    ):
        """Save prediction results."""
        # Save mask
        if self.args.save_mask:
            mask_path = self.output_dir / f'{output_name}_mask.npy'
            np.save(str(mask_path), prediction)
            
            # Also save as PNG (scaled to 0-255)
            mask_img = (prediction * 255 // (self.args.num_classes - 1)).astype(np.uint8)
            Image.fromarray(mask_img).save(self.output_dir / f'{output_name}_mask.png')
        
        # Save overlay
        if self.args.save_overlay:
            fig = visualize_segmentation(
                image=torch.from_numpy(image),
                pred=torch.from_numpy(prediction),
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
            # Single image
            image_paths = [self.args.image]
        elif self.args.input_dir:
            # Directory of images
            input_dir = Path(self.args.input_dir)
            extensions = ['.png', '.jpg', '.jpeg', '.nii', '.nii.gz', '.npy', '.npz']
            image_paths = []
            for ext in extensions:
                image_paths.extend(input_dir.glob(f'*{ext}'))
        else:
            print("Error: Provide either --image or --input_dir")
            return
        
        print(f"\nProcessing {len(image_paths)} images...")
        
        for img_path in image_paths:
            img_path = Path(img_path)
            print(f"  Processing: {img_path.name}")
            
            # Load image
            image = self.load_image(str(img_path))
            if image is None:
                continue
            
            # Predict
            prediction = self.predict(image)
            
            # Save results
            output_name = img_path.stem
            self.save_results(image, prediction, output_name)
        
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
