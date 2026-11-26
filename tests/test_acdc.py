import hashlib
import zipfile

import numpy as np
import pytest

from asympt.datasets import acdc
from asympt.datasets.acdc import ACDCSliceDataset, fetch_acdc
from asympt.datasets.slice_dataset import Adj3


def _write_list(root, split, names):
    (root / 'lists_ACDC').mkdir(parents=True, exist_ok=True)
    (root / 'lists_ACDC' / f'{split}.txt').write_text('\n'.join(names) + '\n')


@pytest.fixture(scope='module')
def acdc_root(tmp_path_factory):
    root = tmp_path_factory.mktemp('acdc') / 'ACDC'
    rng = np.random.default_rng(0)
    for split in ('train', 'valid', 'test'):
        (root / split).mkdir(parents=True)
    train = []
    for case in ('case_001', 'case_004'):
        for ph in ('ED', 'ES'):
            for k in range(3):
                name = f'{case}_slice{ph}_{k}.npz'
                img = (rng.random((224, 224)) * 2 - 1) * 0.3 + k   # float64, not zero-mean
                lab = rng.integers(0, 4, (224, 224)).astype(np.float64)
                np.savez(root / 'train' / name, img=img, label=lab)
                train.append(name)
    _write_list(root, 'train', train)
    _write_list(root, 'valid', [])
    vol = 'case_002_volume_ED.npz'
    np.savez(root / 'test' / vol,
             img=rng.random((3, 224, 224)).astype(np.float32),
             label=rng.integers(0, 4, (3, 224, 224)).astype(np.uint8))
    _write_list(root, 'test', [vol])
    return root


def test_acdc_case_ids_and_slices(acdc_root):
    tr = ACDCSliceDataset(acdc_root, 'train', show_progress=False)
    assert len(tr) == 12
    assert set(tr.cases) == {'case_001_ED', 'case_001_ES', 'case_004_ED', 'case_004_ES'}
    assert set(tr.slices) == {0, 1, 2}
    te = ACDCSliceDataset(acdc_root, 'test', show_progress=False)
    assert len(te) == 3
    assert set(te.cases) == {'case_002_ED'}
    assert sorted(te.slices) == [0, 1, 2]


def test_acdc_adj3_neighbours_stay_in_volume(acdc_root):
    tr = ACDCSliceDataset(acdc_root, 'train', show_progress=False)
    adj = Adj3(tr)
    for i in range(len(tr)):
        assert tr.cases[adj.prev[i]] == tr.cases[i]
        assert tr.cases[adj.next[i]] == tr.cases[i]
    # the un-augmented copy used for validation keeps working with Adj3
    plain = Adj3(tr.without_augmentation())
    assert plain[0]['image'].shape == (3, 224, 224)


def test_acdc_reads_img_key_and_zscores(acdc_root):
    tr = ACDCSliceDataset(acdc_root, 'train', show_progress=False)
    for img, lbl in zip(tr.images, tr.labels):
        assert img.shape == (3, 224, 224)
        assert abs(float(img.mean())) < 1e-4
        assert abs(float(img.std()) - 1.0) < 1e-4
        assert set(lbl.unique().tolist()) <= {0, 1, 2, 3}
    # labels are untouched
    i = next(j for j, (c, s) in enumerate(zip(tr.cases, tr.slices))
             if c == 'case_001_ED' and s == 1)
    raw = np.load(acdc_root / 'train' / 'case_001_sliceED_1.npz')['label']
    assert np.array_equal(tr.labels[i].numpy(), raw.astype(np.int64))


def test_acdc_aug_kwargs_pass_through(acdc_root):
    ds = ACDCSliceDataset(acdc_root, 'train', augment=True, show_progress=False,
                          mirror_flips=False, rot90=False, small_rotation_deg=20.0)
    assert ds.augment and not ds.mirror_flips and not ds.rot90 and ds.small_rotation_deg == 20.0
    assert not ds.without_augmentation().augment


def _fake_zip(path, members):
    with zipfile.ZipFile(path, 'w') as z:
        for name, data in members.items():
            z.writestr(name, data)


def _serve(monkeypatch, blob, match=True):
    def dl(url, path):
        with open(path, 'wb') as f:
            f.write(blob)
    monkeypatch.setattr(acdc, '_download', dl)
    if match:
        monkeypatch.setattr(acdc, 'ACDC_MD5', hashlib.md5(blob).hexdigest())
        monkeypatch.setattr(acdc, 'ACDC_SHA256', hashlib.sha256(blob).hexdigest())


def test_fetch_acdc_rejects_bad_hash(tmp_path, monkeypatch):
    _serve(monkeypatch, b'not a zip file', match=False)
    with pytest.raises(RuntimeError):
        fetch_acdc(tmp_path)
    assert list(tmp_path.glob('*.zip*')) == [] and list(tmp_path.glob('*.part')) == []
    assert not (tmp_path / 'ACDC').exists()


def test_fetch_acdc_extracts_when_hashes_match(tmp_path, monkeypatch):
    src = tmp_path / 'src.zip'
    _fake_zip(src, {'ACDC/lists_ACDC/train.txt': 'a\n', 'ACDC/lists_ACDC/valid.txt': '',
                    'ACDC/lists_ACDC/test.txt': '', 'ACDC/train/a': 'x'})
    _serve(monkeypatch, src.read_bytes())
    monkeypatch.setattr(acdc, 'EXPECTED_ITEMS', {'train': 1, 'valid': 0, 'test': 0})
    dest = tmp_path / 'dest'
    out = fetch_acdc(dest)
    assert out == dest / 'ACDC' and (out / 'lists_ACDC' / 'train.txt').read_text() == 'a\n'
    assert list(dest.glob('*.zip*')) == []


def test_fetch_acdc_one_hash_wrong_still_rejects(tmp_path, monkeypatch):
    blob = b'abc'
    _serve(monkeypatch, blob, match=False)
    monkeypatch.setattr(acdc, 'ACDC_MD5', hashlib.md5(blob).hexdigest())   # md5 right, sha256 wrong
    with pytest.raises(RuntimeError):
        fetch_acdc(tmp_path)
    assert list(tmp_path.glob('*.zip*')) == []


def test_fetch_acdc_blocks_zip_slip(tmp_path, monkeypatch):
    src = tmp_path / 'evil.zip'
    _fake_zip(src, {'../escaped.txt': 'x'})
    _serve(monkeypatch, src.read_bytes())
    dest = tmp_path / 'dest'
    with pytest.raises(RuntimeError):
        fetch_acdc(dest)
    assert not (tmp_path / 'escaped.txt').exists()


def _extracted(root, missing=()):
    items = {'train': ['a', 'b'], 'valid': ['c'], 'test': ['d']}
    for split, names in items.items():
        _write_list(root, split, names)
        (root / split).mkdir(parents=True, exist_ok=True)
        for n in names:
            if f'{split}/{n}' not in missing:
                (root / split / n).write_text('x')
    return {s: len(v) for s, v in items.items()}


def test_fetch_acdc_reuses_extracted_folder(tmp_path, monkeypatch):
    root = tmp_path / 'ACDC'
    monkeypatch.setattr(acdc, 'EXPECTED_ITEMS', _extracted(root))

    def boom(url, path):
        raise AssertionError('must not download')
    monkeypatch.setattr(acdc, '_download', boom)
    assert fetch_acdc(tmp_path) == root


def test_fetch_acdc_refetches_when_a_listed_file_is_missing(tmp_path, monkeypatch):
    root = tmp_path / 'ACDC'
    monkeypatch.setattr(acdc, 'EXPECTED_ITEMS', _extracted(root, missing={'valid/c'}))
    calls = []

    def refused(url, path):
        calls.append(url)
        raise OSError('network down')
    monkeypatch.setattr(acdc, '_download', refused)
    with pytest.raises(OSError):
        fetch_acdc(tmp_path)   # list counts alone would have reused the incomplete folder
    assert len(calls) == 1

    src = tmp_path / 'src.zip'   # a verified re-fetch restores the missing file and is then accepted
    _fake_zip(src, {'ACDC/valid/c': 'x'})
    _serve(monkeypatch, src.read_bytes())
    assert fetch_acdc(tmp_path) == root and (root / 'valid' / 'c').is_file()


def test_download_has_a_timeout(tmp_path, monkeypatch):
    seen = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n):
            return b''

    def fake_urlopen(url, timeout=None):
        seen['timeout'] = timeout
        return Resp()
    monkeypatch.setattr(acdc.urllib.request, 'urlopen', fake_urlopen)
    acdc._download('https://example.invalid/x', tmp_path / 'x')
    assert seen['timeout'] == acdc.DOWNLOAD_TIMEOUT_S == 60
