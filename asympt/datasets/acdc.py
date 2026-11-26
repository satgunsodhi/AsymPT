"""
ACDC (Automated Cardiac Diagnosis Challenge) cardiac-MRI slice dataset and a
hash-verified download.

Data source: MT-UNet's preprocessed copy of ACDC, Zenodo record 15038913
(`ACDC.zip`, publicly downloadable). The 224x224 slices, the label values
(0 = background, 1 = RV, 2 = myocardium, 3 = LV) and the split lists
`lists_ACDC/{train,valid,test}.txt` come from that copy.

Licence and citation: ACDC is released under CC BY-NC-SA 4.0 (non-commercial
use, share-alike, attribution). Anyone using it must cite
O. Bernard et al., "Deep Learning Techniques for Automatic MRI Cardiac
Multi-Structures Segmentation and Diagnosis: Is the Problem Solved?",
IEEE Trans. Med. Imaging 37(11), 2018, doi:10.1109/TMI.2018.2837502.

Layout of the extracted folder (`ACDC/`):
    lists_ACDC/{train,valid,test}.txt   whitespace-separated item names
    train/, valid/   case_XXX_slice{ED,ES}_{k}.npz   keys img (224,224), label (224,224)
    test/            case_XXX_volume_{ED,ES}.npz     keys img (Z,224,224), label (Z,224,224)

End-diastole (ED) and end-systole (ES) are separate volumes, so the case id is
`case_XXX_ED` / `case_XXX_ES`; `Adj3` neighbours therefore never cross phases
or patients.
"""

import hashlib
import os
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Sequence

import numpy as np

from .slice_dataset import SynapseSliceDataset

ACDC_ZIP_URL = 'https://zenodo.org/records/15038913/files/ACDC.zip?download=1'
ACDC_MD5 = 'd49b5659caeb41ec4baa178a3fa46a9c'
ACDC_SHA256 = '6d67069f9a2360af757dea40144b1ea64cd31cee7e015a13f8a2eb1ac59a2b1c'

# Number of items in each split list of the verified copy.
EXPECTED_ITEMS = {'train': 1304, 'valid': 182, 'test': 40}

_SLICE_RE = re.compile(r'^(case_\d+)_slice(ED|ES)_(\d+)$')
_VOLUME_RE = re.compile(r'^(case_\d+)_volume_(ED|ES)$')


def _read_list(root: Path, split: str) -> list:
    return (Path(root) / 'lists_ACDC' / f'{split}.txt').read_text().split()


DOWNLOAD_TIMEOUT_S = 60   # per blocking socket operation: a stalled connection raises instead of hanging


def _download(url: str, path) -> None:
    """Stream `url` to `path` (module-level so tests can replace it)."""
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as resp, open(path, 'wb') as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


def _hashes(path) -> tuple:
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            md5.update(chunk)
            sha.update(chunk)
    return md5.hexdigest(), sha.hexdigest()


def _already_extracted(root: Path) -> bool:
    """True if every split list has the expected item count and every listed file exists."""
    try:
        lists = {s: _read_list(root, s) for s in EXPECTED_ITEMS}
    except OSError:
        return False
    return all(len(lists[s]) == n and all((root / s / item).is_file() for item in lists[s])
               for s, n in EXPECTED_ITEMS.items())


def fetch_acdc(dest_dir) -> Path:
    """Download (if needed), verify and extract ACDC; return `<dest_dir>/ACDC`.

    An existing extracted folder whose three list files have the expected item
    counts, and in which every listed file exists, is reused. Otherwise the zip is downloaded to a temporary name and
    both its md5 and sha256 must match, else the partial file is deleted and
    RuntimeError is raised. Zip members that would land outside `dest_dir` are
    rejected before anything is extracted.
    """
    dest = Path(dest_dir)
    root = dest / 'ACDC'
    if _already_extracted(root):
        return root
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / 'ACDC.zip.part'
    try:
        _download(ACDC_ZIP_URL, tmp)
        md5, sha = _hashes(tmp)
        if md5 != ACDC_MD5 or sha != ACDC_SHA256:
            raise RuntimeError(
                f'ACDC.zip failed verification (md5 {md5}, sha256 {sha}); '
                f'expected md5 {ACDC_MD5}, sha256 {ACDC_SHA256}. The download is '
                f'corrupted or truncated; it was deleted.')
        base = dest.resolve()
        with zipfile.ZipFile(tmp) as z:
            for name in z.namelist():
                target = (base / name).resolve()
                if target != base and base not in target.parents:
                    raise RuntimeError(f'unsafe path in ACDC.zip: {name!r}')
            z.extractall(base)
    finally:
        if tmp.exists():
            tmp.unlink()
    if not _already_extracted(root):
        raise RuntimeError(f'{root} does not hold the expected ACDC split lists '
                           f'{EXPECTED_ITEMS} and their files after extraction')
    return root


class ACDCSliceDataset(SynapseSliceDataset):
    """ACDC slices cached in RAM, same interface as `SynapseSliceDataset`.

    `split` is 'train', 'valid' or 'test'. Items are taken from
    `root/lists_ACDC/{split}.txt` and read from `root/{split}/`. Each cached
    image is the per-slice z-scored slice replicated to 3 channels (the base
    `_prep`; no resize at 224). The number of classes is not stored here.
    """

    def __init__(self, root, split, img_size=224, augment=False, **aug_kwargs):
        if split not in EXPECTED_ITEMS:
            raise ValueError(f"split must be one of {tuple(EXPECTED_ITEMS)}, got {split!r}")
        root = Path(root)
        files = [str(root / split / item) for item in _read_list(root, split)]
        missing = [f for f in files if not os.path.exists(f)]
        if missing:
            raise FileNotFoundError(f'{len(missing)} listed ACDC files missing, e.g. {missing[0]}')
        super().__init__(str(root / split), img_size=img_size, augment=augment,
                         files=files, **aug_kwargs)

    def _load_and_process(self, file):
        name = os.path.basename(file)[:-len('.npz')] if file.endswith('.npz') else os.path.basename(file)
        items = []
        m = _SLICE_RE.match(name)
        if m:
            cid, k = f'{m.group(1)}_{m.group(2)}', int(m.group(3))
            with np.load(file) as data:
                img_t, lbl_t = self._prep(data['img'], data['label'])
            items.append((img_t, lbl_t, cid, k))
            return items
        m = _VOLUME_RE.match(name)
        if m:
            cid = f'{m.group(1)}_{m.group(2)}'
            with np.load(file) as data:
                imgs, lbls = data['img'], data['label']
            for z in range(imgs.shape[0]):
                img_t, lbl_t = self._prep(imgs[z], lbls[z])
                items.append((img_t, lbl_t, cid, z))
            return items
        raise ValueError(f'unrecognised ACDC item name: {os.path.basename(file)}')
