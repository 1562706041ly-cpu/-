"""ac-motor section 4 (register_ac_motor.md): splits, de-duplication, log, standardisation for MCC5-THU Motor.
= mcc5/data_mcc5.py with the motor classes / splits / seeds; source 2000 rpm, targets 1000 / 3000 rpm (sealed).
load(sp, target) -> the dict layout of v33.load (frozen methods run unchanged).
windows(sp, target) -> per-window z-scored angle windows (3 x 2048: 4096 points decimated by 2, FIR, zero phase,
as option A of mcc5-confirm), rows aligned with load(): dict s / a / e."""
import os
import numpy as np
from scipy.stats import spearmanr
from scipy import signal

HERE = '/projects/sandbox/motor/features'
OPEN = f'{HERE}/feat_motor_open.npz'
SEALED = f'{HERE}/feat_motor_sealed.npz'
SEALED_SHA = 'efc489b52bf3c16322f9e3c33a449ff709286248edd78d49905b09bd672fc1bb'
FAULTS = ['bearing_inner_H', 'bearing_outer_H', 'bearing_ball_H', 'broken_bar', 'bend', 'static_eccentricity_H', 'winding_H']
CLASSES = ['health'] + FAULTS
SPLITS = {
    'R0': ('bearing_inner_H', ['broken_bar', 'bend', 'static_eccentricity_H']),
    'R1': ('bearing_outer_H', ['bearing_inner_H', 'static_eccentricity_H', 'winding_H']),
    'R2': ('bearing_ball_H', ['bearing_inner_H', 'static_eccentricity_H', 'winding_H']),
    'R3': ('broken_bar', ['bearing_inner_H', 'bearing_ball_H', 'bend']),
    'R4': ('bend', ['bearing_ball_H', 'broken_bar', 'static_eccentricity_H']),
    'R5': ('static_eccentricity_H', ['bearing_outer_H', 'bend', 'winding_H']),
}
SPL = list(SPLITS)
SRC = 2000
NOLOG = ('_skew',)
UNSEALED = {'ok': False}          # set True only by the confirmation runner after the user agreed


def _check_draw():
    for i, sp in enumerate(SPL):
        rest = [f for j, f in enumerate(FAULTS) if j != i]
        u = np.random.default_rng([20261221, i]).choice(rest, 3, replace=False).tolist()
        assert SPLITS[sp] == (FAULTS[i], sorted(u, key=FAULTS.index)), sp


def _sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def _raw(target):
    z = np.load(OPEN)
    X, names, meta = z['X'], [str(n) for n in z['names']], z['meta']
    assert (meta['nominal_rpm'] == SRC).all()
    if target in (1000, 3000):
        assert UNSEALED['ok'], 'sealed target: not unsealed'
        assert _sha(SEALED) == SEALED_SHA
        s = np.load(SEALED)
        assert [str(n) for n in s['names']] == names
        X, meta = np.concatenate([X, s[f'X{target}']]), np.concatenate([meta, s[f'meta{target}']])
    else:
        assert target == SRC        # smoke test only (source = target = 2000 rpm)
    return X, names, meta


_CACHE = {}


def kept_features():
    """Spearman de-duplication on all 2000 rpm windows (source only), feature-name order, |rho| > 0.95 removed."""
    if 'kept' in _CACHE:
        return _CACHE['kept']
    z = np.load(OPEN)
    X, names = z['X'], [str(n) for n in z['names']]
    rho = spearmanr(X).correlation
    kept = []
    for j in range(len(names)):
        if all(abs(rho[j, k]) <= 0.95 for k in kept):
            kept.append(j)
    _CACHE['kept'] = [names[j] for j in kept]
    return _CACHE['kept']


def _records(meta, idx):
    return sorted(set(meta['record'][idx]))


def label_mask(meta, src_idx, known):
    lab = np.zeros(len(src_idx), bool)
    n = int(np.floor(0.1 * min(int((meta['class_name'][src_idx] == c).sum()) for c in known)))
    for c in known:
        pos = np.where(meta['class_name'][src_idx] == c)[0]
        order = np.lexsort((meta['rev0'][src_idx][pos], meta['record'][src_idx][pos]))
        pos = pos[order]
        recs = _records(meta[src_idx], pos)
        R = len(recs)
        quota = {r: n // R + (1 if k < n % R else 0) for k, r in enumerate(recs)}
        perm = np.random.default_rng([20261221, 100 + CLASSES.index(c)]).permutation(len(pos))
        for p in perm:
            r = meta['record'][src_idx][pos[p]]
            if quota[r] > 0:
                lab[pos[p]] = True
                quota[r] -= 1
        assert sum(quota.values()) == 0 and lab[meta['class_name'][src_idx] == c].sum() == n
    return lab


def build(sp, target):
    _check_draw()
    kf, uf = SPLITS[sp]
    names_cls = ['health', kf] + uf
    X, names, meta = _raw(target)
    cols = [names.index(n) for n in kept_features()]
    X = X[:, cols].copy()
    for j, n in enumerate(kept_features()):
        if not n.endswith(NOLOG):
            assert (X[:, j] > 0).all(), n
            X[:, j] = np.log(X[:, j])
    cid = {c: i for i, c in enumerate(names_cls)}
    inc = np.isin(meta['class_name'], names_cls)
    n_open = int((meta['nominal_rpm'] == SRC).sum()) if target != SRC else len(meta)
    row = np.arange(len(meta))
    si = np.where(inc & (row < n_open) & (meta['nominal_rpm'] == SRC))[0]
    ti = np.where(inc & (meta['nominal_rpm'] == target) & ((row >= n_open) if target != SRC else True))[0]
    part = np.zeros(len(ti), np.int64)
    for c in names_cls:
        pos = np.where(meta['class_name'][ti] == c)[0]
        for k, r in enumerate(_records(meta[ti], pos)):
            part[pos[meta['record'][ti][pos] == r]] = k % 2
    ys = np.array([cid[c] for c in meta['class_name'][si]], np.int64)
    yt = np.array([cid[c] for c in meta['class_name'][ti]], np.int64)
    lab = label_mask(meta, si, ['health', kf])
    return dict(X=X, si=si, ti=ti, part=part, ys=ys, yt=yt, lab=lab, names_cls=names_cls, meta=meta, n_open=n_open)


def load(sp, target):
    b = build(sp, target)
    X, si, ti, part = b['X'], b['si'], b['ti'], b['part']
    Xs, Xa, Xe = X[si], X[ti[part == 0]], X[ti[part == 1]]
    ms_, ss_ = Xs.mean(0), Xs.std(0); ss_[ss_ == 0] = 1
    ma_, sa_ = Xa.mean(0), Xa.std(0); sa_[sa_ == 0] = 1
    return dict(Xs=(Xs - ms_) / ss_, Xa=(Xa - ma_) / sa_, Xe=(Xe - ma_) / sa_, ys=b['ys'], lab=b['lab'],
                ya=b['yt'][part == 0], ye=b['yt'][part == 1], inst_s=b['meta']['record'][si],
                known=[0, 1], unknown=[2, 3, 4])


def _dec(W):
    out = np.empty((len(W), W.shape[1], W.shape[2] // 2), np.float32)
    for i in range(0, len(W), 256):
        out[i:i + 256] = signal.decimate(np.asarray(W[i:i + 256], np.float64), 2, ftype='fir', zero_phase=True, axis=-1)
    return out


def windows(sp, target):
    import v40                                      # zn = per-window, per-channel z-score (frozen)
    b = build(sp, target)
    ws = np.load(f'{HERE}/win_motor_{SRC}.npz')
    wt = ws if target == SRC else np.load(f'{HERE}/win_motor_{target}.npz')
    Ws = ws['W']
    Wt = wt['W']
    ms, mt = ws['meta'], wt['meta']
    si, ti, part = b['si'], b['ti'], b['part']
    ti_local = ti - (b['n_open'] if target != SRC else 0)
    assert np.array_equal(ms['record'][si], b['meta']['record'][si]) and np.array_equal(mt['record'][ti_local], b['meta']['record'][ti])
    assert np.array_equal(mt['rev0'][ti_local], b['meta']['rev0'][ti])
    Wa, We = Wt[ti_local[part == 0]], Wt[ti_local[part == 1]]
    return dict(s=v40.zn(_dec(Ws[si])), a=v40.zn(_dec(Wa)), e=v40.zn(_dec(We)))
