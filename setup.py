from setuptools import setup, find_packages

setup(
    name="asympt",
    version="0.2.0",
    # One namespaced package; generic top-level names (models / datasets / utils)
    # clashed with e.g. HuggingFace `datasets` when pip-installed.
    packages=find_packages(include=["asympt", "asympt.*"]),
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "timm>=0.9.0",
        "monai>=1.3.0",
        "nibabel",
        "SimpleITK",
        "medpy",
        "einops",
        "numpy",
        "scipy",
        "pandas",
        "h5py",
        "matplotlib",
        "pyyaml",
        "tqdm"
    ],
    author="Satgun Sodhi",
    description="AsymPT: Asymmetric Parallel Transformer for Medical Image Segmentation",
    python_requires=">=3.9",
)
