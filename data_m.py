"""a2-gear section 3 (register_a2_gear.md): MCC5 gearbox, health + 6 M-level faults. = motor/data_motor.py with the
gearbox classes / splits / seeds; source 3000 rpm, targets 1000 / 2000 rpm (sealed). Windows already decimated to
2048 points by extract_mcc5_m.py (option A); here only per-window z-score (v40.zn)."""
import os
import numpy as np
from scipy.stats import spearmanr

HERE = '/projects/sandbox/mcc5/features_m'
OPEN = f'{HERE}/feat_m_open3000.npz'
SEALED = f'{HERE}/feat_m_sealed.npz'
SEALED_SHA = 'b4d3294567a44f41a47e90c07dd8da3ae54aa49c772c0144deb77a33c06cae5e'
FAULTS = ['gear_pitting_M', 'gear_wear_M', 'teeth_crack_M', 'teeth_break_M', 'teeth_break_and_bearing_inner_M',
          'teeth_break_and_bearing_outer_M']
CLASSES = ['health'] + FAULTS
SPLITS = {
    'G0': ('gear_pitting_M', ['gear_wear_M', 'teeth_crack_M', 'teeth_break_and_bearing_outer_M']),
    'G1': ('gear_wear_M', ['teeth_crack_M', 'teeth_break_M', 'teeth_break_and_bearing_inner_M']),
    'G2': ('teeth_crack_M', ['gear_wear_M', 'teeth_break_and_bearing_inner_M', 'teeth_break_and_bearing_outer_M']),
    'G3': ('teeth_break_M', ['gear_wear_M', 'teeth_break_and_bearing_inner_M', 'teeth_break_and_bearing_outer_M']),
    'G4': ('teeth_break_and_bearing_inner_M', ['gear_pitting_M', 'gear_wear_M', 'teeth_crack_M']),
    'G5': ('teeth_break_and_bearing_outer_M', ['gear_pitting_M', 'gear_wear_M', 'teeth_crack_M']),
}
SPL = list(SPLITS)
SRC = 3000
NOLOG = ('_skew',)
UNSEALED = {'ok': False}          # set True only by the confirmation runner after the user agreed


def _check_draw():
    for i, sp in enumerate(SPL):
        rest = [f for j, f in enumerate(FAULTS) if j != i]
        u = np.random.default_rng([20261222, i]).choice(rest, 3, replace=False).tolist()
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
    if target in (1000, 2000):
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
    """Spearman de-duplication on all 3000 rpm windows (source only), feature-name order, |rho| > 0.95 removed."""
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
        perm = np.random.default_rng([20261222, 100 + CLASSES.index(c)]).permutation(len(pos))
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


def _win(nom):
    import glob
    P = sorted(glob.glob(f'{HERE}/win_m_{nom}_part*.npz'))
    W, rec, rev = [], [], []
    for p in P:
        z = np.load(p)
        assert int(z['row0']) == sum(len(w) for w in W)
        W.append(z['W']); rec.append(z['record']); rev.append(z['rev0'])
    return np.concatenate(W), np.concatenate(rec), np.concatenate(rev)


def windows(sp, target):
    import v40
    b = build(sp, target)
    Ws, rs, vs = _win(SRC)
    Wt, rt, vt = (Ws, rs, vs) if target == SRC else _win(target)
    si, ti, part = b['si'], b['ti'], b['part']
    ti_local = ti - (b['n_open'] if target != SRC else 0)
    assert np.array_equal(rs[si], b['meta']['record'][si]) and np.array_equal(vs[si], b['meta']['rev0'][si])
    assert np.array_equal(rt[ti_local], b['meta']['record'][ti]) and np.array_equal(vt[ti_local], b['meta']['rev0'][ti])
    f = lambda W: v40.zn(np.asarray(W, np.float32))
    return dict(s=f(Ws[si]), a=f(Wt[ti_local[part == 0]]), e=f(Wt[ti_local[part == 1]]))
