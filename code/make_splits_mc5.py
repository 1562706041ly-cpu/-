"""mcc5-confirm: build the 6 baseline split files (3000 -> 1000 rpm) on the user's PC. CPU only, numpy + scipy.

Inputs (from extract_mcc5.py, kept locally): win_mcc5_3000.npz, win_mcc5_1000.npz (angle windows, (N, 6, 4096), float16).
Source rows and labelled mask come from src_index_mc5.npz (computed in the sandbox with data_mcc5.py from the open
features, i.e. the same rows / labels the methods use). Target rows / T_adapt-T_eval: the rule of register_mcc5_v1.md
sec. 2 (records sorted per class, alternating), applied to the 1000 rpm metadata here.
Option A (register_mcc5_confirm.md): every window is decimated 4096 -> 2048 points (scipy.signal.decimate, FIR,
zero phase; 128 points / revolution, orders up to 64).
Output: <out>/mc5_M{0..5}_f16.npz (cs_adapter layout) and <out>/data_sha256_mc5.json.
Usage: python make_splits_mc5.py <folder with win_mcc5_*.npz> <output folder>
"""
import hashlib
import json
import os
import sys

import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
SPL = ['M0', 'M1', 'M2', 'M3', 'M4', 'M5']


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def decim(W):
    out = np.empty((len(W), W.shape[1], W.shape[2] // 2), np.float16)
    for i in range(0, len(W), 256):
        x = W[i:i + 256].astype(np.float64)
        out[i:i + 256] = signal.decimate(x, 2, ftype='fir', zero_phase=True, axis=-1).astype(np.float16)
    return out


def part_rule(meta, ti, classes):
    part = np.zeros(len(ti), np.int64)
    for c in classes:
        pos = np.where(meta['class_name'][ti] == c)[0]
        for k, r in enumerate(sorted(set(meta['record'][ti][pos]))):
            part[pos[meta['record'][ti][pos] == r]] = k % 2
    return part


def meta_cs(meta, idx, sev_map):
    m = np.zeros(len(idx), dtype=[('pool_index', 'i8'), ('installation', 'U80'), ('class_name', 'U40'), ('severity', 'i8'),
                                  ('record', 'U90'), ('column', 'i8'), ('start', 'i8')])
    m['pool_index'] = idx
    m['installation'] = meta['file'][idx]
    m['class_name'] = meta['class_name'][idx]
    m['severity'] = [sev_map.get(str(s), 0) for s in meta['severity'][idx]]
    m['record'] = meta['record'][idx]
    m['column'] = 0
    m['start'] = meta['rev0'][idx]
    return m


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    exp = json.load(open(os.path.join(HERE, 'win_sha256_mc5.json')))
    for f in ('win_mcc5_3000.npz', 'win_mcc5_1000.npz'):
        h = sha256(os.path.join(src, f))
        if h != exp[f]:
            sys.exit(f'STOP: {f} sha256 differs from manifest_mcc5_features.json')
        print(f, 'sha256 OK', flush=True)
    I = np.load(os.path.join(HERE, 'src_index_mc5.npz'))
    w3 = np.load(os.path.join(src, 'win_mcc5_3000.npz'))
    w1 = np.load(os.path.join(src, 'win_mcc5_1000.npz'))
    m3, m1 = w3['meta'], w1['meta']
    assert np.array_equal(m3['record'], I['rec3000']) and np.array_equal(m3['rev0'], I['rev3000'])
    print('decimating 3000 rpm windows ...', flush=True)
    X3 = decim(w3['W'])
    print('decimating 1000 rpm windows ...', flush=True)
    X1 = decim(w1['W'])
    assert np.isfinite(X3.astype(np.float32)).all() and np.isfinite(X1.astype(np.float32)).all()
    sev = {'H': 3}
    shas = {}
    for sp in SPL:
        classes = [str(c) for c in I[f'{sp}_classes']]
        cid = {c: i for i, c in enumerate(classes)}
        si = I[f'{sp}_si']
        assert [cid[c] for c in m3['class_name'][si]] == I[f'{sp}_ys'].tolist()
        ti = np.where(np.isin(m1['class_name'], classes))[0]
        part = part_rule(m1, ti, classes)
        D = dict(X_src=X3[si], y_src=I[f'{sp}_ys'].astype(np.int64), lab_src=I[f'{sp}_lab'].astype(bool),
                 meta_src=meta_cs(m3, si, sev), X_tgt=X1[ti],
                 y_tgt=np.array([cid[c] for c in m1['class_name'][ti]], np.int64), part_tgt=part.astype(np.int8),
                 meta_tgt=meta_cs(m1, ti, sev), known_labels=np.array([0, 1]), unknown_labels=np.array([2, 3, 4]),
                 class_names=np.array(classes), source_domain=np.array('3000'), target_domain=np.array('1000'),
                 split=np.array(sp))
        p = os.path.join(out, f'mc5_{sp}_f16.npz')
        np.savez(p, **D)
        shas[f'mc5_{sp}_f16.npz'] = sha256(p)
        print(f'{sp}: source {len(si)} (labelled {int(D["lab_src"].sum())}), T_adapt {int((part == 0).sum())}, '
              f'T_eval {int((part == 1).sum())}', flush=True)
    json.dump(dict(note='sha256 of the mcc5-confirm baseline split files (written by make_splits_mc5.py)', files=shas),
              open(os.path.join(out, 'data_sha256_mc5.json'), 'w'), indent=1)
    print('done ->', out, flush=True)


if __name__ == '__main__':
    main()
