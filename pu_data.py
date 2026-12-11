"""pu-v1 splits and method input (register_pu_v1.md sections 1-2). load(sp) returns the same dict as v33.load."""
import json
import numpy as np

ROOT = '/projects/sandbox/pu-v1'
SPL = ['P1_folda', 'P1_foldb', 'P2_folda', 'P2_foldb']
COMBO = {'P1': ('H', 'OR', 'IR', 'CB'), 'P2': ('H', 'IR', 'OR', 'CB')}     # label 0, 1 known; 2, 3 unknown
SRC, TGT = 'N15_M07_F10', 'N09_M07_F10'
RNG_SEED = 20261211
N_LAB = 48

_m = np.load(f'{ROOT}/pool_pu_v1.npz', mmap_mode='r')
META = {k: np.asarray(_m[k]) for k in ('cond', 'bearing', 'cls', 'meas', 'win', 'rpm')}
_f = np.load(f'{ROOT}/features_pu_v1.npz')
F_ALL, NAMES, BAD = _f['F'], list(_f['names']), _f['bad_speed']


def bearing_parts():
    """Target bearings per class -> part A / B (first ceil(0.6 n) after a seeded shuffle of the sorted list)."""
    rng = np.random.default_rng(RNG_SEED)
    out = {}
    for c in ('H', 'OR', 'IR', 'CB'):
        bs = sorted(set(META['bearing'][META['cls'] == c]))
        p = list(rng.permutation(bs))
        k = int(np.ceil(0.6 * len(p)))
        out[c] = (sorted(p[:k]), sorted(p[k:]))
    return out


def split_indices(sp):
    combo, fold = sp.split('_')
    labels = {c: i for i, c in enumerate(COMBO[combo])}
    good = ~BAD
    src = np.where((META['cond'] == SRC) & good)[0]
    tgt = np.where((META['cond'] == TGT) & good)[0]
    parts = bearing_parts()
    A = set(b for c in parts for b in parts[c][0])
    inA = np.array([META['bearing'][i] in A for i in tgt])
    part = np.where(inA, 0, 1) if fold == 'folda' else np.where(inA, 1, 0)        # 0 = T_adapt, 1 = T_eval
    y = np.array([labels[c] for c in META['cls']])
    # labelled source: N_LAB per known class, round robin over the class's bearings (seeded)
    rng = np.random.default_rng(RNG_SEED + (0 if combo == 'P1' else 1))
    lab = np.zeros(len(src), bool)
    for c in COMBO[combo][:2]:
        bs = sorted(set(META['bearing'][src][META['cls'][src] == c]))
        pools = {b: list(rng.permutation(np.where(META['bearing'][src] == b)[0])) for b in bs}
        n, k = 0, 0
        while n < N_LAB:
            b = bs[k % len(bs)]
            if pools[b]:
                lab[pools[b].pop()] = True; n += 1
            k += 1
    return src, tgt, part, y, lab


def kept_features():
    """Source-only Spearman |rho| > 0.95 redundancy removal, list order (identical for all splits: uses all source windows)."""
    from scipy.stats import spearmanr
    src = np.where((META['cond'] == SRC) & ~BAD)[0]
    var = [j for j in range(len(NAMES)) if np.std(F_ALL[src, j]) > 0]          # constant features dropped
    R = np.abs(spearmanr(F_ALL[src][:, var]).correlation)
    keep = []
    for a, j in enumerate(var):
        if all(R[a, var.index(k)] <= 0.95 for k in keep):
            keep.append(j)
    return keep


KEEP = kept_features()
LOGSET = [j for j in KEEP if np.all(F_ALL[~BAD, j] > 0)]


def load(sp):
    src, tgt, part, y, lab = split_indices(sp)
    X = F_ALL[:, KEEP].copy()
    for jj, j in enumerate(KEEP):
        if j in LOGSET:
            X[:, jj] = np.log(X[:, jj])
    ta, te = tgt[part == 0], tgt[part == 1]
    Xs, Xa, Xe = X[src], X[ta], X[te]
    ms_, ss_ = Xs.mean(0), Xs.std(0); ss_[ss_ == 0] = 1
    ma_, sa_ = Xa.mean(0), Xa.std(0); sa_[sa_ == 0] = 1
    return dict(Xs=(Xs - ms_) / ss_, Xa=(Xa - ma_) / sa_, Xe=(Xe - ma_) / sa_, ys=y[src], lab=lab, ya=y[ta], ye=y[te],
                inst_s=META['bearing'][src], known=[0, 1], unknown=[2, 3], idx=dict(src=src, ta=ta, te=te))


if __name__ == '__main__':
    print('features kept', len(KEEP), 'of', len(NAMES), '; log', len(LOGSET))
    print('parts', json.dumps(bearing_parts()))
    for sp in SPL:
        d = load(sp)
        print(sp, 'src', len(d['ys']), 'lab', int(d['lab'].sum()), 'adapt', len(d['ya']), np.bincount(d['ya']), 'eval', len(d['ye']), np.bincount(d['ye']))
    json.dump(dict(kept=[NAMES[j] for j in KEEP], log=[NAMES[j] for j in LOGSET], parts=bearing_parts()),
              open(f'{ROOT}/kept_features_pu_v1.json', 'w'), indent=1)
