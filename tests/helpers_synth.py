"""Test helpers (sys.path setup, tiny synthetic split files, synthetic VMD banks). Nothing here is used by the
experiments; a synthetic bank is built only inside a temporary directory and is never shipped."""
import gc
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
os.environ.setdefault('PUMP_DEVICE', 'cpu')

import numpy as np  # noqa: E402

L = 256
C = 4
N_REC, N_PER = 6, 10            # recordings per installation, windows per recording


def zn(X):
    return (X - X.mean(-1, keepdims=True)) / np.maximum(X.std(-1, keepdims=True), 1e-8)


def make_signals(rng, cls, n):
    t = np.arange(L)[None, None, :]
    f = 5 + 9 * cls + rng.uniform(-1, 1, (n, 1, 1))
    ph = rng.uniform(0, 6.28, (n, C, 1))
    amp = rng.uniform(0.8, 1.2, (n, C, 1)) * (1 + 0.2 * np.arange(C)[None, :, None])
    return (amp * np.sin(2 * np.pi * f * t / L + ph) + 0.5 * rng.standard_normal((n, C, L))).astype(np.float32)


def make_split(path, seed=0, with_val=True, n_rec=N_REC, n_per=N_PER):
    """5 classes (0,1 known), 2 train installations per class, val installation 1 per class. Train records
    '<installation>|m<k>' have N_PER windows. Val windows: val_part alternates by recording (0 = T_adapt, 1 = T_eval)."""
    rng = np.random.default_rng(seed)
    X, y, inst, meas, rec = [], [], [], [], []
    for c in range(5):
        for ins in (2, 3):
            for m in range(n_rec):
                X.append(make_signals(rng, c, n_per)); y += [c] * n_per
                inst += [f'cls{c} {ins}'] * n_per; meas += [m] * n_per; rec += [f'cls{c} {ins}|m{m}'] * n_per
    X = np.concatenate(X)
    d = dict(X_train=X, y_train=np.array(y, np.int64), train_installation=np.array(inst), train_measurement=np.array(meas),
             train_recording=np.array(rec), train_pool_index=np.arange(len(y), dtype=np.int64))
    if with_val:
        Xv, yv, part, vrec = [], [], [], []
        for c in range(5):
            for m in range(4):
                Xv.append(make_signals(rng, c, N_PER)); yv += [c] * N_PER; part += [m % 2] * N_PER; vrec += [f'cls{c} 1|m{m}'] * N_PER
        d.update(X_val=np.concatenate(Xv), y_val=np.array(yv, np.int64), val_part=np.array(part, np.int8),
                 val_recording=np.array(vrec), val_pool_index=len(y) + np.arange(len(yv), dtype=np.int64))
    np.savez(path, **d)
    return d


def make_bank(npz_path, out_path, M=3, seed=0):
    """Synthetic pool bank (N_pool, C, M, L) float16 whose modes sum to the z-scored windows; json manifest."""
    with np.load(npz_path) as dz:
        d = {k: dz[k] for k in dz.files}
    rng = np.random.default_rng(seed)
    pools = [(d['X_train'], d['train_pool_index'])]
    if 'X_val' in d:
        pools.append((d['X_val'], d['val_pool_index']))
    n_pool = int(max(p.max() for _, p in pools)) + 1
    bank = np.zeros((n_pool, C, M, L), np.float16)
    for X, pi in pools:
        Z = zn(X.astype(np.float32))
        w = rng.dirichlet(np.ones(M), size=(len(Z), C))
        bank[pi] = (Z[:, :, None, :] * w[:, :, :, None]).astype(np.float16)
    np.save(out_path, bank)
    with open(out_path, 'rb') as fh:
        h = hashlib.sha256(fh.read()).hexdigest()
    Path(str(out_path)[:-4] + '.json').write_text(json.dumps(dict(bank_sha256=h, shape=list(bank.shape))))
    return h


def open_files_under(root):
    """Paths below root that this process still holds open (file descriptors) or memory-mapped, read from /proc (Linux).
    Windows refuses to delete such files (WinError 32), Linux does not, so cleanup in TempDir fails on Linux too.
    Returns [] where /proc is not available (there the OS itself enforces the rule)."""
    root = os.path.realpath(root)
    found = set()
    try:
        for fd in os.listdir('/proc/self/fd'):
            try:
                t = os.readlink(f'/proc/self/fd/{fd}')
            except OSError:
                continue
            if t.startswith(root + os.sep):
                found.add(t)
        with open('/proc/self/maps', encoding='utf-8', errors='replace') as fh:
            for ln in fh:
                parts = ln.rstrip('\n').split(None, 5)
                if len(parts) == 6 and parts[5].split(' (deleted)')[0].startswith(root + os.sep):
                    found.add(parts[5])
    except OSError:
        return []
    return sorted(found)


class TempDir(tempfile.TemporaryDirectory):
    """TemporaryDirectory that emulates the Windows rule: cleanup fails with AssertionError if a file below it is still
    open or memory-mapped (close VmdBank / NpzFile objects before leaving the block)."""
    def cleanup(self):
        gc.collect()
        leaks = open_files_under(self.name)
        super().cleanup()
        if leaks:
            raise AssertionError(f'files still open or memory-mapped at cleanup (WinError 32 on Windows): {leaks}')


def real_data():
    p = os.environ.get('DA_TEST_DATA', '/projects/sandbox/data-v2-work/out_v2/motor2_100_ch1245_C1_fold1.npz')
    return Path(p) if Path(p).exists() else None
