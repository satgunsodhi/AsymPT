"""
AsymPT: RAM-cached Synapse slice dataset (as used by AsymPT_Workflow.ipynb),
the adjacent-slice wrapper `Adj3`, and the held-out validation split helpers.

`SynapseSliceDataset` is the dataset that was previously defined inline in the
notebook (Cell "3.2 Data Loading"). Behaviour is unchanged; the augmentation
block was only factored out into `augment_pair()` so that `Adj3` can apply the
*same* spatial/intensity augmentation to a 3-slice stack in a single call.
"""

import copy
import os
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Sequence, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler


class SynapseSliceDataset(Dataset):
    """Pre-cached dataset: loads and preprocesses all data into RAM at init.

    Each cached image is (3, H, W): one CT slice z-score normalised per slice
    and replicated to 3 channels. Tracks case ID and slice index per sample.
    """

    def __init__(self, data_dir, img_size=224, augment=False, advanced_augment=True,
                 cases: Sequence[str] = None, show_progress=True, mirror_flips=True,
                 rot90=True, small_rotation_deg=0.0, files: Sequence[str] = None):
        self.img_size = img_size
        self.augment = augment
        self.advanced_augment = advanced_augment and augment
        # Random horizontal / vertical flips mirror the anatomy while the left / right kidney
        # labels stay put, so the model cannot use body side to tell the kidneys apart.
        # mirror_flips=False keeps only the 90-degree rotations (which do not mirror).
        self.mirror_flips = mirror_flips
        # Random 90-degree rotations (k ~ U{0..3}) turn 3 of 4 training slices away from the
        # upright orientation every test slice has. rot90=False keeps slices upright;
        # small_rotation_deg > 0 then adds a rotation by U(-d, d) degrees with probability 0.5
        # (TransUNet's `random_rotate` uses d = 20). The defaults reproduce the v3 recipe exactly.
        self.rot90 = rot90
        self.small_rotation_deg = float(small_rotation_deg)

        if files is None:
            files = [
                os.path.join(data_dir, f)
                for f in sorted(os.listdir(data_dir))
                if f.endswith('.h5') or f.endswith('.npz')
            ]
        else:  # explicit file list (e.g. ACDC's split lists): skip the directory listing
            files = list(files)
        if cases is not None:  # optional: restrict to a subset of cases (tests)
            keep = set(cases)
            files = [f for f in files if os.path.basename(f).split('_')[0].split('.')[0] in keep]

        self.images, self.labels, self.cases, self.slices = [], [], [], []

        split_name = os.path.basename(os.path.normpath(data_dir))
        print(f'Pre-loading {len(files)} files from {split_name}...')

        workers = min(16, max(4, (os.cpu_count() or 4) * 2))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            it = ex.map(self._load_and_process, files)
            if show_progress:
                try:
                    from tqdm import tqdm
                    it = tqdm(it, total=len(files), desc=f'Caching {split_name}')
                except ImportError:
                    pass
            for item_list in it:
                for img, lbl, cid, s_idx in item_list:
                    self.images.append(img)
                    self.labels.append(lbl)
                    self.cases.append(cid)
                    self.slices.append(s_idx)

        print(f'✓ Cached {len(self.images)} slices (pre-resized to {img_size}x{img_size})')

    # ── loading ──────────────────────────────────────────────────────────────
    def _prep(self, img_arr, lbl_arr):
        img_t = torch.from_numpy(np.asarray(img_arr)).float()
        lbl_t = torch.from_numpy(np.asarray(lbl_arr)).long()
        if img_t.ndim == 2:
            img_t = img_t.unsqueeze(0).repeat(3, 1, 1)
        elif img_t.shape[0] == 1:
            img_t = img_t.repeat(3, 1, 1)
        if img_t.shape[-2:] != (self.img_size, self.img_size):
            img_t = F.interpolate(img_t.unsqueeze(0), size=(self.img_size, self.img_size),
                                  mode='bilinear', align_corners=False).squeeze(0)
            lbl_t = F.interpolate(lbl_t.unsqueeze(0).unsqueeze(0).float(),
                                  size=(self.img_size, self.img_size),
                                  mode='nearest').squeeze(0).squeeze(0).long()
        mean = img_t.mean(); std = img_t.std() + 1e-8
        img_t = (img_t - mean) / std  # per-slice z-score
        return img_t, lbl_t

    def _load_and_process(self, file):
        fname = os.path.basename(file)
        items = []
        if file.endswith('.h5'):
            # 3D volume file: case id is filename prefix (case0001.npy.h5)
            cid = fname.replace('.npy.h5', '').replace('.h5', '')
            with h5py.File(file, 'r') as f:
                imgs = f['image'][:]
                lbls = f['label'][:]
            for i in range(imgs.shape[0]):
                img_t, lbl_t = self._prep(imgs[i], lbls[i])
                items.append((img_t, lbl_t, cid, i))
        else:
            # 2D slice file: case0005_slice000.npz
            name = fname.replace('.npz', '')
            cid = name.split('_')[0]
            s_match = re.search(r'slice(\d+)', name)
            s_idx = int(s_match.group(1)) if s_match else 0
            with np.load(file) as data:
                img_t, lbl_t = self._prep(data['image'], data['label'])
            items.append((img_t, lbl_t, cid, s_idx))
        return items

    def __len__(self):
        return len(self.images)

    def without_augmentation(self) -> 'SynapseSliceDataset':
        """Un-augmented copy that shares the cached tensors (no extra RAM)."""
        other = copy.copy(self)
        other.augment = False
        other.advanced_augment = False
        return other

    # ── augmentation ─────────────────────────────────────────────────────────
    def _elastic_deform(self, image, label, alpha=6.0, grid_size=6):
        """Fast elastic deformation via coarse random grid upsampled to full resolution."""
        grid_size = int(grid_size)
        H, W = image.shape[-2], image.shape[-1]
        dx = (torch.rand(1, 1, grid_size, grid_size) * 2 - 1) * alpha
        dy = (torch.rand(1, 1, grid_size, grid_size) * 2 - 1) * alpha
        dx = F.interpolate(dx, size=(H, W), mode='bilinear', align_corners=True)
        dy = F.interpolate(dy, size=(H, W), mode='bilinear', align_corners=True)
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing='ij')
        grid_x = (grid_x + dx[0, 0] / W).clamp(-1, 1)
        grid_y = (grid_y + dy[0, 0] / H).clamp(-1, 1)
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
        image = F.grid_sample(image.unsqueeze(0), grid, align_corners=True,
                              mode='bilinear', padding_mode='reflection').squeeze(0)
        label = F.grid_sample(label.unsqueeze(0).unsqueeze(0).float(), grid,
                              align_corners=True, mode='nearest',
                              padding_mode='reflection').squeeze(0).squeeze(0).long()
        return image, label

    def _random_cutout(self, image, label, n_holes=1, max_h=32, max_w=32):
        """Random cutout: zero-out rectangular patches in the image (all channels)."""
        H, W = image.shape[-2], image.shape[-1]
        for _ in range(n_holes):
            h = random.randint(16, max_h)
            w = random.randint(16, max_w)
            y = random.randint(0, H - h)
            x = random.randint(0, W - w)
            image[:, y:y+h, x:x+w] = 0.0
        return image, label

    def augment_pair(self, image: torch.Tensor, label: torch.Tensor):
        """Apply the training augmentation to a (C, H, W) image and (H, W) label.

        Every operation acts identically on all channels, so a stacked
        (z-1, z, z+1) input receives exactly one spatial transform.
        """
        import torchvision.transforms.functional as TF

        # ── Geometric augmentations (applied to both image + label) ──
        if getattr(self, 'mirror_flips', True):   # reflections (see __init__); rotations below are kept either way
            if random.random() > 0.5:
                image = torch.flip(image, dims=[2]); label = torch.flip(label, dims=[1])
            if random.random() > 0.5:
                image = torch.flip(image, dims=[1]); label = torch.flip(label, dims=[0])
        if getattr(self, 'rot90', True):
            k = random.randint(0, 3)
            if k > 0:
                image = torch.rot90(image, k, dims=[1, 2])
                label = torch.rot90(label, k, dims=[0, 1])
        deg = getattr(self, 'small_rotation_deg', 0.0)
        if deg > 0 and random.random() > 0.5:
            angle = random.uniform(-deg, deg)
            fill = image.amin(dim=(1, 2)).tolist()   # each channel's minimum (air), as in the scale-crop
            image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR, fill=fill)
            label = TF.rotate(label.unsqueeze(0), angle, interpolation=TF.InterpolationMode.NEAREST,
                              fill=[0]).squeeze(0)

        # ── Elastic deformation ──
        if self.advanced_augment and random.random() > 0.5:
            alpha = random.uniform(4.0, 8.0)
            image, label = self._elastic_deform(image, label, alpha=alpha, grid_size=6)

        # ── Random scale-crop ──
        if self.advanced_augment and random.random() > 0.5:
            H, W = image.shape[-2], image.shape[-1]
            scale = random.uniform(0.85, 1.15)
            new_h = int(H * scale); new_w = int(W * scale)
            image = F.interpolate(image.unsqueeze(0), size=(new_h, new_w),
                                  mode='bilinear', align_corners=False).squeeze(0)
            label = F.interpolate(label.unsqueeze(0).unsqueeze(0).float(),
                                  size=(new_h, new_w), mode='nearest').squeeze(0).squeeze(0).long()
            if new_h >= H and new_w >= W:
                # Zoom in: random crop back to H x W
                y0 = random.randint(0, new_h - H)
                x0 = random.randint(0, new_w - W)
                image = image[:, y0:y0+H, x0:x0+W]
                label = label[y0:y0+H, x0:x0+W]
            else:
                # Zoom out: place the shrunken slice at a random offset on an
                # H x W canvas filled with each channel's minimum (air) and
                # background label. (Resizing back up would only blur.)
                y0 = random.randint(0, H - new_h)
                x0 = random.randint(0, W - new_w)
                fill = image.amin(dim=(1, 2), keepdim=True)
                canvas = fill.expand(-1, H, W).clone()
                canvas[:, y0:y0+new_h, x0:x0+new_w] = image
                lab = torch.zeros((H, W), dtype=label.dtype)
                lab[y0:y0+new_h, x0:x0+new_w] = label
                image, label = canvas, lab

        # ── Intensity augmentations (image only) ──
        if random.random() > 0.5:
            scale = 0.9 + 0.2 * random.random(); shift = (random.random() - 0.5) * 0.2
            image = image * scale + shift
        if random.random() > 0.5:
            noise = torch.randn_like(image) * random.uniform(0.02, 0.08)
            image = image + noise
        if random.random() > 0.5:
            sigma = random.uniform(0.5, 1.5)
            image = TF.gaussian_blur(image, kernel_size=5, sigma=sigma)

        # ── Cutout ──
        if self.advanced_augment and random.random() > 0.5:
            image, label = self._random_cutout(image, label, n_holes=random.randint(1, 2))
        return image, label

    def __getitem__(self, idx):
        image = self.images[idx].clone()
        label = self.labels[idx].clone()
        if self.augment:
            image, label = self.augment_pair(image, label)
        return {'image': image, 'label': label,
                'case': self.cases[idx], 'slice': self.slices[idx]}


class Adj3(Dataset):
    """Adjacent-slice input: channels = slices (z-1, z, z+1) of the same case.

    * Neighbours are taken in sorted-slice-index order within each case and
      clamped at the volume ends (first slice: z-1 -> z; last: z+1 -> z).
    * Each channel is the per-slice z-scored slice (normalised before stacking).
    * The stack is built BEFORE augmentation, and `base.augment_pair` is called
      once, so all three slices share one spatial transform.
    * label / case / slice come from slice z.

    Args:
        base: a SynapseSliceDataset (its `augment` flag controls augmentation).
        idxs: indices into `base` exposed by this dataset (e.g. a case subset).
    """

    def __init__(self, base: SynapseSliceDataset, idxs: Sequence[int] = None):
        self.base = base
        self.idxs = list(range(len(base))) if idxs is None else [int(i) for i in idxs]
        self.prev, self.next = build_neighbour_maps(base.cases, base.slices)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, j):
        z = self.idxs[j]
        b = self.base
        image = torch.stack([b.images[self.prev[z]][0],
                             b.images[z][0],
                             b.images[self.next[z]][0]])  # new tensor
        label = b.labels[z].clone()
        if b.augment:
            image, label = b.augment_pair(image, label)
        return {'image': image, 'label': label, 'case': b.cases[z], 'slice': b.slices[z]}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def build_neighbour_maps(cases: Sequence[str], slices: Sequence[int]) -> Tuple[Dict[int, int], Dict[int, int]]:
    """Dataset-index -> previous / next dataset-index in the same case (clamped)."""
    by_case = defaultdict(list)
    for i, (c, s) in enumerate(zip(cases, slices)):
        by_case[c].append((int(s), i))
    prev, nxt = {}, {}
    for c, lst in by_case.items():
        lst.sort()
        s_sorted = [s for s, _ in lst]
        if len(set(s_sorted)) != len(s_sorted):
            raise ValueError(f'{c}: duplicate slice indices')
        order = [i for _, i in lst]
        for k, i in enumerate(order):
            prev[i] = order[max(k - 1, 0)]
            nxt[i] = order[min(k + 1, len(order) - 1)]
    return prev, nxt


def case_to_indices(ds) -> Dict[str, List[int]]:
    """case id -> dataset indices sorted by slice index."""
    out = defaultdict(list)
    for i, c in enumerate(ds.cases):
        out[c].append(i)
    return {c: sorted(v, key=lambda i: ds.slices[i]) for c, v in sorted(out.items())}


def organ_weighted_sampler(labels: Sequence[torch.Tensor], idxs: Sequence[int], organ: int = 2,
                           factor: float = 3.0, generator: torch.Generator = None) -> WeightedRandomSampler:
    """Sampler that draws slices containing `organ` `factor` times as often.

    `weights[j]` belongs to position j of the subset (as in `Adj3(base, idxs)`), i.e. to
    base slice idxs[j]. Draws are with replacement, len(idxs) per epoch. Pass the SAME
    generator to the DataLoader: `train_scratch` reseeds `train_loader.generator` every
    epoch, which then also reseeds this sampler (resume-stable batches).
    """
    w = torch.tensor([float(factor) if bool((labels[int(i)] == organ).any()) else 1.0 for i in idxs],
                     dtype=torch.double)
    return WeightedRandomSampler(w, num_samples=len(w), replacement=True, generator=generator)


def organ_voxel_counts(ds, case: str, organs=range(1, 9)) -> Dict[int, int]:
    idx = case_to_indices(ds)[case]
    counts = {o: 0 for o in organs}
    for i in idx:
        lab = ds.labels[i]
        for o in organs:
            counts[o] += int((lab == o).sum())
    return counts


def pick_val_cases(ds, n: int = 3, seed: int = 42, required_organs=(2, 3, 4, 6), max_tries: int = 1000):
    """Draw n held-out cases from the training cases.

    Draw: lst = sorted(train_cases); random.Random(seed).shuffle(lst); lst[:n].
    If any drawn case lacks a required organ (gallbladder 2, left kidney 3,
    right kidney 4, pancreas 6), re-draw with seed+1, seed+2, ...

    Returns (val_cases, seed_used, presence, attempts): presence maps each
    chosen case -> {organ: voxel_count}; attempts lists (seed, draw, ok).
    """
    train_cases = sorted(set(ds.cases))
    counts_cache = {}
    attempts = []
    for s in range(seed, seed + max_tries):
        lst = sorted(train_cases)
        random.Random(s).shuffle(lst)
        pick = lst[:n]
        ok = True
        for c in pick:
            if c not in counts_cache:
                counts_cache[c] = organ_voxel_counts(ds, c)
            if any(counts_cache[c][o] == 0 for o in required_organs):
                ok = False
        attempts.append((s, pick, ok))
        if ok:
            return pick, s, {c: counts_cache[c] for c in pick}, attempts
    raise RuntimeError('No valid held-out draw found')


def run_adj3_checks(base_aug: SynapseSliceDataset, base_noaug: SynapseSliceDataset,
                    idxs: Sequence[int], seed: int = 42, n_aug_checks: int = 8) -> List[Tuple[str, bool, str]]:
    """Task 3 acceptance tests. Raises AssertionError on the first failure.

    Returns a list of (test name, passed, detail) rows for logging.
    """
    assert base_aug.augment and not base_noaug.augment, 'need one augmented and one un-augmented base'
    adj_aug, adj_plain = Adj3(base_aug, idxs), Adj3(base_noaug, idxs)
    results = []

    def _seed(s):
        random.seed(s); np.random.seed(s); torch.manual_seed(s)

    # Non-edge sample positions (both neighbours exist inside the same case)
    by_case = case_to_indices(base_noaug)
    rng = random.Random(seed)
    interior = [j for j, z in enumerate(adj_plain.idxs)
                if adj_plain.prev[z] != z and adj_plain.next[z] != z]
    probe = rng.sample(interior, min(n_aug_checks, len(interior)))

    # 1. Determinism with augmentation ON and a fixed seed
    for j in probe:
        _seed(seed); a = adj_aug[j]
        _seed(seed); b = adj_aug[j]
        assert torch.equal(a['image'], b['image']) and torch.equal(a['label'], b['label']), \
            f'non-deterministic augmented item {j}'
    results.append(('aug ON, fixed seed: same item twice is identical', True, f'{len(probe)} items'))

    # 2. Middle channel == base item's channel 0 (no aug: exact; aug: same seed)
    for j in range(len(adj_plain)):
        z = adj_plain.idxs[j]
        assert torch.equal(adj_plain[j]['image'][1], base_noaug[z]['image'][0]), f'middle channel mismatch at {j}'
        assert torch.equal(adj_plain[j]['label'], base_noaug[z]['label'])
    results.append(('middle channel == base channel 0 (aug OFF, all items)', True, f'{len(adj_plain)} items'))
    # With augmentation ON and identical seeds, the stack must receive exactly
    # the base item's transform. Additive Gaussian noise is drawn independently
    # per channel (as in the original pipeline), so channel k is compared with
    # channel k of the replicated base item: middle (1) vs base channel 1.
    max_diff = 0.0
    for j in probe:
        z = adj_aug.idxs[j]
        _seed(seed); a = adj_aug[j]
        _seed(seed); b = base_aug[z]
        assert torch.equal(a['label'], b['label']), f'augmented label mismatch at {j}'
        d = float((a['image'][1] - b['image'][1]).abs().max())
        max_diff = max(max_diff, d)
        assert d < 1e-4, f'augmented middle channel mismatch at {j}: {d}'
    results.append(('aug ON, same seed: middle channel + label == base item (same transform)', True,
                    f'{len(probe)} items, max |diff| = {max_diff:.2e}'))

    # 3. Channels 0/2 are z-1 / z+1 of the same case (non-edge); edges clamp
    n_interior = n_edge = 0
    for j in range(len(adj_plain)):
        z = adj_plain.idxs[j]
        p, q = adj_plain.prev[z], adj_plain.next[z]
        img = adj_plain[j]['image']
        c = base_noaug.cases[z]
        assert base_noaug.cases[p] == c and base_noaug.cases[q] == c, f'neighbour crosses case at {j}'
        assert torch.equal(img[0], base_noaug.images[p][0]) and torch.equal(img[2], base_noaug.images[q][0])
        order = by_case[c]
        k = order.index(z)
        if 0 < k < len(order) - 1:
            assert base_noaug.slices[p] == base_noaug.slices[z] - 1, f'ch0 is not z-1 at {j}'
            assert base_noaug.slices[q] == base_noaug.slices[z] + 1, f'ch2 is not z+1 at {j}'
            n_interior += 1
        else:
            assert (k == 0 and p == z) or (k == len(order) - 1 and q == z), f'edge not clamped at {j}'
            n_edge += 1
    results.append(('ch0 = z-1, ch2 = z+1, same case (non-edge); edges clamped', True,
                    f'{n_interior} interior, {n_edge} edge'))

    # 4. Shapes
    s = adj_aug[probe[0]]
    H = base_noaug.img_size
    assert tuple(s['image'].shape) == (3, H, H), s['image'].shape
    assert tuple(s['label'].shape) == tuple(base_noaug[adj_aug.idxs[probe[0]]]['label'].shape)
    results.append(('image (3,224,224), label shape unchanged', True,
                    f"image {tuple(s['image'].shape)}, label {tuple(s['label'].shape)}"))
    return results


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn: derive python/numpy seeds from torch's worker seed."""
    ws = torch.initial_seed() % 2 ** 32
    np.random.seed(ws)
    random.seed(ws)
