# setup.py (add this to your repo root)
from setuptools import setup, find_packages

setup(
    name="asympt",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "timm>=0.9.0",
        "monai>=1.3.0",
        "nibabel",
        "SimpleITK",
        "medpy",
        "einops",
        "numpy",
        "scipy",
        "h5py",
        "matplotlib",
        "tqdm"
    ],
    author="Satgun Sodhi",
    description="AsymPT: Asymmetric Parallel Transformer for Medical Image Segmentation",
    python_requires=">=3.8",
)
