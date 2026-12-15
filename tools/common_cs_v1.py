"""Shared constants and helpers for data-cs-v1 (cross-condition: source Motor 2 100 %, target Motor 2 50 %).

Motor 2 at 75 % speed is sealed: no path in this package may refer to it.  `assert_allowed_path` is called on
every archive path before extraction and on every cache path before reading or writing.
"""
import hashlib
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # .../data-cs75-v1
ROOT100 = '/projects/sandbox/data-cs-v1'                                   # 100 % cache reused read-only
ARCHIVE = '/projects/sandbox/raw-bruinsma/outer/Dataset/Dataset.7z'
EXTRACTOR = '/projects/sandbox/.work/7zz/7zz'
DOMAINS = ('100', '75')                    # confirm-75: source 100 %, target 75 % (unsealed)
SOURCE, TARGET = '100', '75'
CHANNELS = (1, 2, 4, 5)
FS = 20000
COL_LEN = 240000                           # 12 s x 20 kHz
COLS_PER_RECORD = 5                        # 5 x 12 s = one 60 s measurement
WIN = 2048
N_PER_INST = 160
EXCL_TOL = 0.20                            # column exclusion: |rms / median - 1| > 0.20 in any used channel
LABEL_FRACTION = 0.10
LABEL_SEED = 20261204                      # the only seed in the package (labelled-window selection)

CLASSES = {  # class name -> installations (identical folder names in both domains)
    'healthy': ['healthy 1', 'healthy 2', 'healthy 3'],
    'motor BPFO': ['bearing bpfo 1', 'bearing bpfo 2', 'bearing bpfo 3'],
    'motor BPFI': ['bearing bpfi 1', 'bearing bpfi 2'],
    'pump bearing': ['bearing pump 1', 'bearing pump 2', 'bearing pump 3'],
    'impeller': ['impeller 1', 'impeller 2', 'impeller 3'],
    'soft foot': ['soft foot 1', 'soft foot 2'],
}
INSTALLATIONS = [i for v in CLASSES.values() for i in v]                 # fixed order, 16 installations
CLASS_OF = {i: c for c, v in CLASSES.items() for i in v}
COMBOS = {
    'C1': dict(known=['healthy', 'motor BPFO'], unknown=['impeller', 'pump bearing', 'soft foot']),
    'C2': dict(known=['healthy', 'motor BPFI'], unknown=['impeller', 'pump bearing', 'motor BPFO']),
    'C3': dict(known=['healthy', 'soft foot'], unknown=['impeller', 'pump bearing', 'motor BPFI']),
}
FOLDS = ('a', 'b')


def severity(inst):
    return int(inst.rsplit(' ', 1)[1])


def assert_allowed_path(p):
    s = str(p).replace('\\', '/')
    if '/50/' in s or 'Motor-2_50' in s:
        raise SystemExit(f'confirm-75 package must not read 50 % data: {s}')


def archive_path(dom, inst, ch):
    if dom not in DOMAINS:
        raise SystemExit(f'domain {dom} not allowed')
    p = f'Vibration/Motor-2/{dom}/{inst}/Vibration_Motor-2_{dom}_time-{inst}-ch{ch}.csv'
    assert_allowed_path(p)
    return p


def cache_dir(dom, inst, valid=True):
    d = os.path.join(ROOT100 if dom == '100' else ROOT, 'raw_cache' if valid else 'raw_cache_excluded', dom, inst)
    assert_allowed_path(d)
    return d


def col_file(dom, inst, col, valid=True):
    return os.path.join(cache_dir(dom, inst, valid), f'col_{col:03d}.npy')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def column_rms(a):
    """a: (COL_LEN, 4) float32 -> rms per channel after mean removal, float64"""
    x = a.astype(np.float64)
    x -= x.mean(0)
    return np.sqrt((x * x).mean(0))


def exclusion(rms):
    """rms: (n_col, 4) float64 for one folder -> (valid bool (n_col,), median (4,), rel deviation (n_col, 4))"""
    med = np.median(rms, axis=0)
    dev = rms / med - 1.0
    return ~(np.abs(dev) > EXCL_TOL).any(1), med, dev


def load_json(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def dump_json(obj, p):
    with open(p, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.write('\n')
