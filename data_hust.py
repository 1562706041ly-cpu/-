"""hust-v1 sections 2-4 (register_hust.md): splits, labels, de-duplication, log, standardisation.
load(sp, target) -> the dict layout of v33.load; windows(sp, target) -> raw float16 windows (rows aligned with load).
Source 40 Hz; targets 20 / 70 Hz sealed (UNSEALED guard); target = 40 only for the smoke test."""
import hashlib, json, os
import numpy as np
from scipy.stats import spearmanr

HERE = '/projects/sandbox/hust/features'
OPEN, SEALED = f'{HERE}/feat_hust_open.npz', f'{HERE}/feat_hust_sealed.npz'
SEALED_SHA = json.load(open(f'{HERE}/manifest_hust.json'))['outputs']['feat_hust_sealed.npz']
FAULTS = ['motor_mech', 'lbearing_outer', 'shaft_crack', 'rbearing_inner', 'housing_warp', 'pulley_ecc', 'gear_missing']
CLASSES = ['health'] + FAULTS
SPLITS = {k: (v[0], v[1]) for k, v in json.load(open('/projects/sandbox/hust/splits_hust.json')).items()}
SPL = list(SPLITS)
SRC = 40
NOLOG = ('_skew',)
UNSEALED = {'ok': False}


def _check_draw():
    for i, sp in enumerate(SPL):
        rest = [f for f in FAULTS if f != FAULTS[i]]
        u = sorted(np.random.default_rng([20261223, i]).choice(rest, 3, replace=False).tolist(), key=FAULTS.index)
        assert SPLITS[sp] == (FAULTS[i], u), sp


def _raw(target):
    z = np.load(OPEN)
    X, names, meta = z['X'], [str(n) for n in z['names']], z['meta']
    n_open = len(meta)
    if target in (20, 70):
        assert UNSEALED['ok'], 'sealed target: not unsealed'
        assert hashlib.sha256(open(SEALED, 'rb').read()).hexdigest() == SEALED_SHA
        s = np.load(SEALED)
        X, meta = np.concatenate([X, s[f'X{target}']]), np.concatenate([meta, s[f'meta{target}']])
    else:
        assert target == SRC
    return X, names, meta, n_open


_C = {}


def kept_features():
    if 'k' not in _C:
        z = np.load(OPEN); X, names = z['X'], [str(n) for n in z['names']]
        rho = spearmanr(X).correlation
        kept = []
        for j in range(len(names)):
            if all(abs(rho[j, k]) <= 0.95 for k in kept):
                kept.append(j)
        _C['k'] = [names[j] for j in kept]
    return _C['k']


def label_mask(meta, si, known):
    lab = np.zeros(len(si), bool)
    n = int(np.floor(0.1 * min(int((meta['class_name'][si] == c).sum()) for c in known)))
    for c in known:
        pos = np.where(meta['class_name'][si] == c)[0]
        pos = pos[np.lexsort((meta['win'][si][pos], meta['block'][si][pos]))]
        blocks = sorted(set(meta['block'][si][pos].tolist()))
        quota = {b: n // len(blocks) + (1 if k < n % len(blocks) else 0) for k, b in enumerate(blocks)}
        perm = np.random.default_rng([20261223, 100 + CLASSES.index(c)]).permutation(len(pos))
        for p in perm:
            b = int(meta['block'][si][pos[p]])
            if quota[b] > 0:
                lab[pos[p]] = True; quota[b] -= 1
        assert sum(quota.values()) == 0
    return lab


def build(sp, target):
    _check_draw()
    kf, uf = SPLITS[sp]
    names_cls = ['health', kf] + uf
    X, names, meta, n_open = _raw(target)
    cols = [names.index(n) for n in kept_features()]
    X = X[:, cols].copy()
    for j, n in enumerate(kept_features()):
        if not n.endswith(NOLOG):
            assert (X[:, j] > 0).all(), n
            X[:, j] = np.log(X[:, j])
    cid = {c: i for i, c in enumerate(names_cls)}
    inc = np.isin(meta['class_name'], names_cls)
    row = np.arange(len(meta))
    si = np.where(inc & (row < n_open))[0]
    ti = np.where(inc & ((row >= n_open) if target != SRC else (row < n_open)))[0]
    part = (meta['block'][ti] % 2).astype(np.int64)              # even blocks -> T_adapt, odd -> T_eval
    ys = np.array([cid[c] for c in meta['class_name'][si]], np.int64)
    yt = np.array([cid[c] for c in meta['class_name'][ti]], np.int64)
    return dict(X=X, si=si, ti=ti, part=part, ys=ys, yt=yt, lab=label_mask(meta, si, ['health', kf]), meta=meta,
                n_open=n_open)


def load(sp, target):
    b = build(sp, target)
    X, si, ti, part = b['X'], b['si'], b['ti'], b['part']
    Xs, Xa, Xe = X[si], X[ti[part == 0]], X[ti[part == 1]]
    ms_, ss_ = Xs.mean(0), Xs.std(0); ss_[ss_ == 0] = 1
    ma_, sa_ = Xa.mean(0), Xa.std(0); sa_[sa_ == 0] = 1
    return dict(Xs=(Xs - ms_) / ss_, Xa=(Xa - ma_) / sa_, Xe=(Xe - ma_) / sa_, ys=b['ys'], lab=b['lab'],
                ya=b['yt'][part == 0], ye=b['yt'][part == 1], inst_s=b['meta']['record'][si], known=[0, 1], unknown=[2, 3, 4])


def windows(sp, target):
    b = build(sp, target)
    ws = np.load(f'{HERE}/win_hust_{SRC}.npz')
    wt = ws if target == SRC else np.load(f'{HERE}/win_hust_{target}.npz')
    si, ti, part = b['si'], b['ti'], b['part']
    tl = ti - (b['n_open'] if target != SRC else 0)
    assert np.array_equal(ws['meta']['record'][si], b['meta']['record'][si])
    assert np.array_equal(wt['meta']['record'][tl], b['meta']['record'][ti]) and np.array_equal(wt['meta']['win'][tl], b['meta']['win'][ti])
    return dict(s=ws['W'][si], a=wt['W'][tl[part == 0]], e=wt['W'][tl[part == 1]])
