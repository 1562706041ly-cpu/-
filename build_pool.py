"""pu-v1 pool (register_pu_v1.md section 1): windows of N15_M07_F10 and N09_M07_F10, 3 channels at 16 kHz, 8192 points,
7 per measurement. Output pool_pu_v1.npz: X (N,3,8192) float32, cond, bearing, cls (0 healthy, 'OR', 'IR', 'CB'), meas, win, rpm."""
import glob, os, sys
import numpy as np
import scipy.io as sio
from scipy.signal import resample_poly
from multiprocessing import Pool

RAW = '/projects/sandbox/raw-paderborn/mat'
OUT = '/projects/sandbox/pu-v1'
CONDS = ('N15_M07_F10', 'N09_M07_F10')
CLS = {**{f'K00{i}': 'H' for i in range(1, 7)},
       **{b: 'OR' for b in 'KA01 KA03 KA04 KA05 KA06 KA07 KA08 KA09 KA15 KA16 KA22 KA30'.split()},
       **{b: 'IR' for b in 'KI01 KI03 KI05 KI07 KI08 KI16 KI17 KI18 KI21'.split()},
       **{b: 'CB' for b in 'KB23 KB24 KB27 KI04 KI14'.split()}}
W, NW = 8192, 7


def one(args):
    cond, b, m = args
    f = f'{RAW}/{b}/{cond}_{b}_{m}.mat'
    r = sio.loadmat(f)
    k = [x for x in r if not x.startswith('_')][0]
    Y = r[k]['Y'][0, 0]
    ch = {str(Y[0, i]['Name'][0]): np.asarray(Y[0, i]['Data'], float).ravel() for i in range(Y.shape[1])}
    sig = [resample_poly(ch[n], 1, 4) for n in ('vibration_1', 'phase_current_1', 'phase_current_2')]
    L = min(len(s) for s in sig)
    assert L >= W * NW, (f, L)
    sp = ch['speed']
    out = []
    for w in range(NW):
        x = np.stack([s[w * W:(w + 1) * W] for s in sig]).astype(np.float32)
        a, e = int(w * W / 4), int((w + 1) * W / 4)            # 16 kHz -> 4 kHz index
        out.append((x, float(np.mean(sp[a:e])), w))
    return cond, b, m, out


if __name__ == '__main__':
    todo = [(c, b, m) for c in CONDS for b in sorted(CLS) for m in range(1, 21)]
    X, meta = [], []
    with Pool(8) as p:
        for cond, b, m, out in p.imap(one, todo, chunksize=4):
            for x, rpm, w in out:
                X.append(x); meta.append((cond, b, CLS[b], m, w, rpm))
    X = np.stack(X)
    cond, bear, cls, meas, win, rpm = (np.array(v) for v in zip(*meta))
    np.savez(f'{OUT}/pool_pu_v1.npz', X=X, cond=cond, bearing=bear, cls=cls, meas=meas.astype(int), win=win.astype(int),
             rpm=rpm.astype(float))
    print(X.shape, {c: int((cond == c).sum()) for c in CONDS}, 'rpm', {c: (rpm[cond == c].min(), rpm[cond == c].max()) for c in CONDS})
