"""mcc5-v1 sections 2-3 (register_mcc5_v1.md, sha256 5f5ba29e...): splits, de-duplication, log, standardisation.
load(sp, target=2000) returns the same dict layout as v33.load, so the frozen methods run unchanged."""
import hashlib
import json
import os

import numpy as np
from scipy.stats import spearmanr

HERE = '/projects/sandbox/mcc5'
OPEN = f'{HERE}/features/feat_mcc5_open.npz'
SEALED = f'{HERE}/features/feat_mcc5_sealed1000.npz'          # only after unsealing
FAULTS = ['miss_teeth', 'gear_pitting_H', 'gear_wear_H', 'teeth_crack_H', 'teeth_break_H',
          'teeth_break_and_bearing_inner_H', 'teeth_break_and_bearing_outer_H']
CLASSES = ['health'] + FAULTS
SPLITS = {
    'M0': ('miss_teeth', ['gear_wear_H', 'teeth_crack_H', 'teeth_break_and_bearing_inner_H']),
    'M1': ('gear_pitting_H', ['miss_teeth', 'teeth_crack_H', 'teeth_break_and_bearing_outer_H']),
    'M2': ('gear_wear_H', ['miss_teeth', 'teeth_crack_H', 'teeth_break_and_bearing_outer_H']),
    'M3': ('teeth_crack_H', ['gear_wear_H', 'teeth_break_H', 'teeth_break_and_bearing_inner_H']),
    'M4': ('teeth_break_H', ['teeth_crack_H', 'teeth_break_and_bearing_inner_H', 'teeth_break_and_bearing_outer_H']),
    'M5': ('teeth_break_and_bearing_inner_H', ['gear_pitting_H', 'gear_wear_H', 'teeth_crack_H']),
}
SPL = list(SPLITS)
NOLOG = ('_skew',)


def _check_draw():
    for i, sp in enumerate(SPL):
        rest = [f for j, f in enumerate(FAULTS) if j != i]
        u = np.random.default_rng([20261216, i]).choice(len(rest), 3, replace=False)
        assert SPLITS[sp] == (FAULTS[i], [rest[k] for k in sorted(u)]), sp


def _raw(target):
    z = np.load(OPEN)
    X, names, meta = z['X'], [str(n) for n in z['names']], z['meta']
    if target == 1000:
        s = np.load(SEALED)
        assert [str(n) for n in s['names']] == names
        X, meta = np.concatenate([X, s['X']]), np.concatenate([meta, s['meta']])
    return X, names, meta


_CACHE = {}


def kept_features():
    """Spearman de-duplication on all 3000 rpm windows (source only), in feature-name order, |rho| > 0.95 removed."""
    if 'kept' in _CACHE:
        return _CACHE['kept']
    X, names, meta = _raw(2000)
    S = X[meta['nominal_rpm'] == 3000]
    rho = spearmanr(S).correlation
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
        perm = np.random.default_rng([20261216, 100 + CLASSES.index(c)]).permutation(len(pos))
        for p in perm:
            r = meta['record'][src_idx][pos[p]]
            if quota[r] > 0:
                lab[pos[p]] = True
                quota[r] -= 1
        assert sum(quota.values()) == 0 and lab[meta['class_name'][src_idx] == c].sum() == n
    return lab


def build(sp, target=2000):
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
    si = np.where(inc & (meta['nominal_rpm'] == 3000))[0]
    ti = np.where(inc & (meta['nominal_rpm'] == target))[0]
    part = np.zeros(len(ti), np.int64)
    for c in names_cls:
        pos = np.where(meta['class_name'][ti] == c)[0]
        for k, r in enumerate(_records(meta[ti], pos)):
            part[pos[meta['record'][ti][pos] == r]] = k % 2
    ys = np.array([cid[c] for c in meta['class_name'][si]], np.int64)
    yt = np.array([cid[c] for c in meta['class_name'][ti]], np.int64)
    lab = label_mask(meta, si, ['health', kf])
    return dict(X=X, si=si, ti=ti, part=part, ys=ys, yt=yt, lab=lab, names_cls=names_cls, meta=meta)


def load(sp, target=2000):
    b = build(sp, target)
    X, si, ti, part = b['X'], b['si'], b['ti'], b['part']
    Xs, Xa, Xe = X[si], X[ti[part == 0]], X[ti[part == 1]]
    ms_, ss_ = Xs.mean(0), Xs.std(0); ss_[ss_ == 0] = 1
    ma_, sa_ = Xa.mean(0), Xa.std(0); sa_[sa_ == 0] = 1
    return dict(Xs=(Xs - ms_) / ss_, Xa=(Xa - ma_) / sa_, Xe=(Xe - ma_) / sa_, ys=b['ys'], lab=b['lab'],
                ya=b['yt'][part == 0], ye=b['yt'][part == 1], inst_s=b['meta']['record'][si],
                known=[0, 1], unknown=[2, 3, 4])


def summary(target=2000):
    out = dict(kept=len(kept_features()), kept_names=kept_features(), splits={})
    for sp in SPL:
        b = build(sp, target)
        m = b['meta']
        rows = {}
        for i, c in enumerate(b['names_cls']):
            s = b['ys'] == i
            t = b['yt'] == i
            rows[c] = dict(label=i, src=int(s.sum()), src_lab=int((b['lab'] & s).sum()),
                           adapt=int((t & (b['part'] == 0)).sum()), adapt_rec=len(_records(m[b['ti']], np.where(t & (b['part'] == 0))[0])),
                           eval=int((t & (b['part'] == 1)).sum()), eval_rec=len(_records(m[b['ti']], np.where(t & (b['part'] == 1))[0])))
        out['splits'][sp] = rows
    return out


if __name__ == '__main__':
    s = summary(2000)
    json.dump(s, open(f'{HERE}/splits_mcc5_2000.json', 'w'), indent=1)
    print('kept features', s['kept'])
    for sp, rows in s['splits'].items():
        print(sp, {c: (v['src'], v['src_lab'], f"{v['adapt']}/{v['adapt_rec']}", f"{v['eval']}/{v['eval_rec']}") for c, v in rows.items()})
