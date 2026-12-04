"""Shared constants and helpers for feat-cs-v1.

Only reads /projects/sandbox/data-cs-v1/{raw_cache/100,raw_cache/50,pool_cs_v1.npz,splits}.
Never touches raw-bruinsma or any 75 % path.
"""
import os
import re
import hashlib
import numpy as np

ROOT = '/projects/sandbox/feat-cs-v1'
DATA = '/projects/sandbox/data-cs-v1'
CACHE = os.path.join(DATA, 'raw_cache')
POOL = os.path.join(DATA, 'pool_cs_v1.npz')
SPLITS = os.path.join(DATA, 'splits')
FEATLIST = '/projects/sandbox/feat-list-v1/特征清单_v1.md'
FEATLIST_SHA = '2f31bbe9025ef1f8f8c4edb6c78f98d80e17258787c094f7f71601e564d9e1a5'

FS = 20000.0
CHANNELS = [1, 2, 4, 5]
DOMAINS = ('100', '50')
G_MM = 9806.65          # g -> mm/s^2

# nameplate / drive setting (no labels)
POLES = 4
MAINS = 50.0
RATED_RPM = 1475.0
SETTING = {'100': 1.0, '50': 0.5}
OVERVIEW_RPM = {'100': 1480.0, '50': 740.0}   # measurement overview, used only for checking

NSEG = 65536
HOP = NSEG // 2

# bearing geometry (orders of f_r), standard catalogue dimensions, 0 deg contact
def bearing_orders(n, d, D, alpha_deg=0.0):
    c = d / D * np.cos(np.deg2rad(alpha_deg))
    return dict(BPFO=n / 2 * (1 - c), BPFI=n / 2 * (1 + c),
                BSF=D / (2 * d) * (1 - c ** 2), FTF=0.5 * (1 - c))

MOTOR_BRG = dict(type='6309', n=8, d=17.462, D=72.5, alpha=0.0)   # d = 11/16 in; D = (45+100)/2
PUMP_BRG = dict(type='6308', n=8, d=15.081, D=65.0, alpha=0.0)     # as in feature list
MO = bearing_orders(MOTOR_BRG['n'], MOTOR_BRG['d'], MOTOR_BRG['D'])
PO = bearing_orders(PUMP_BRG['n'], PUMP_BRG['d'], PUMP_BRG['D'])
Z_BLADES = 6


def assert_allowed(path):
    p = os.path.abspath(path)
    if 'raw-bruinsma' in p or re.search(r'(^|[/_\- ])75($|[/_\- %])', p) or 'raw_cache_excluded' in p:
        raise RuntimeError('forbidden path: ' + p)
    return p


def sha256(path):
    h = hashlib.sha256()
    with open(assert_allowed(path), 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def record_columns():
    """dict record_key -> sorted list of valid column file paths (raw_cache only)."""
    out = {}
    for dom in DOMAINS:
        ddir = assert_allowed(os.path.join(CACHE, dom))
        for inst in sorted(os.listdir(ddir)):
            idir = os.path.join(ddir, inst)
            for fn in sorted(os.listdir(idir)):
                m = re.match(r'col_(\d+)\.npy$', fn)
                if not m:
                    continue
                c = int(m.group(1))
                key = f'{dom}|{inst}|r{c // 5}'
                out.setdefault(key, []).append(os.path.join(idir, fn))
    return out


def load_col(path):
    return np.load(assert_allowed(path)).astype(np.float64)   # (240000, 4)
