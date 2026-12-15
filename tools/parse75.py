"""parse_csv copied verbatim from data-cs-v1/tools/build_raw_cache_cs_v1.py."""
import numpy as np
from common_cs_v1 import COL_LEN


def parse_csv(path):
    with open(path, encoding='ascii') as f:
        hdr = f.readline().rstrip('\r\n').split(',')
    n = len(hdr) - 1
    if hdr[0] != 'time' or hdr[1:] != [str(i) for i in range(n)]:
        raise SystemExit(f'unexpected header in {path}: {hdr[:5]}')
    a = np.loadtxt(path, delimiter=',', skiprows=1, dtype=np.float64)
    if a.shape != (COL_LEN, n + 1):
        raise SystemExit(f'unexpected shape {a.shape} in {path}')
    t = a[:, 0]
    tdev = float(np.abs(t - np.arange(1, COL_LEN + 1) / 20000.0).max())
    v = a[:, 1:].astype(np.float32)
    rt = float(np.abs(v.astype(np.float64) - a[:, 1:]).max())            # float32 round-trip error
    return v, tdev, rt


