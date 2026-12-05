"""v32-cs: design v3.2 (addendum_v3_2.md, sha256 5462731c...). One job = (split, seed).
Reads only feat-cs-v1 features, data-cs-v1 splits and enc-cs-v1 code (read-only). No 75 % data.
See decisions_prerun.md for every implementation choice."""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, '/projects/sandbox/enc-cs-v1')
import torch
import enc                                     # also imports feat-cs-v1 baseline (BL) and common
from enc import norm, cosv, evaluate_idx
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

BL = enc.BL
OUT = '/projects/sandbox/v32-cs'
SPL = BL.SPL
SEEDS = (0, 1, 2)
KS_RULE = range(3, 10)
NSUB = 300
FN = json.load(open('/projects/sandbox/feat-cs-v1/feature_names_cs_v1.json'))['features']
UNIT = {f['name']: f['unit'] for f in FN}
SHORT_COLS = [j for j, n in enumerate(BL.kept) if UNIT[n] == 'S']
assert len(SHORT_COLS) == 57 and all(dict(zip(BL.names, BL.z['unit']))[n] == UNIT[n] for n in BL.kept)


def load(sp):
    d = enc.load_split(sp)
    s = np.load(enc.assert_allowed(f'{enc.SPLITS}/cs_{sp}.npz'))
    mt, part = s['meta_tgt'], s['part_tgt']
    d['rec_e'] = mt['record'][part == 1]
    assert np.all(d['rec_a'] == mt['record'][part == 0])
    d['inst_e'] = mt['installation'][part == 1]
    d['inst_a'] = mt['installation'][part == 0]
    return d


def deshift(Zs, Za, Ze):
    mu_s, mu_t = Zs.mean(0), Za.mean(0)
    return norm(Zs - mu_s), norm(Za - mu_t), norm(Ze - mu_t)


# ------------------------------------------------------------------ matching
def energy(P, Q, chord=False):
    """V-statistic energy distance with base distance 1-cos (or chord sqrt(2-2cos)) on unit vectors."""
    def dist(A, B):
        c = np.clip(A @ B.T, -1, 1)
        return np.sqrt(np.maximum(2 - 2 * c, 0)) if chord else 1 - c
    return 2 * dist(P, Q).mean() - dist(P, P).mean() - dist(Q, Q).mean()


def protos(Ss, d):
    return [Ss[d['lab'] & (d['ys'] == k)] for k in d['known']]


def match_cos(cent, elig, P):
    pm = [p.mean(0) for p in P]
    M = np.array([[1 - cosv(cent[q], p) for p in pm] for q in elig])
    r, c = linear_sum_assignment(M)
    return {int(elig[a]): int(b) for a, b in zip(r, c)}


def match_energy(Sa, la, elig, P, seed):
    rng = np.random.default_rng(seed)
    E, Ec, ident = [], [], []
    for q in elig:
        ix = np.where(la == q)[0]
        if len(ix) > NSUB:
            ix = rng.choice(ix, NSUB, replace=False)
        X = Sa[ix]
        row, rowc = [], []
        for p in P:
            e = energy(X, p)
            ident.append(abs(e - np.sum((X.mean(0) - p.mean(0)) ** 2)))
            row.append(e)
            rowc.append(energy(X, p, chord=True))
        E.append(row)
        Ec.append(rowc)
    out = {}
    for tag, M in (('e', np.array(E)), ('c', np.array(Ec))):
        r, c = linear_sum_assignment(M)
        out[tag] = {int(elig[a]): int(b) for a, b in zip(r, c)}
    return out['e'], out['c'], float(max(ident))


def match_D(la, ya, elig, d):
    M = np.array([[np.sum((la == q) & (ya == k)) for k in d['known']] for q in elig])
    r, c = linear_sum_assignment(-M)
    return {int(elig[a]): int(b) for a, b in zip(r, c)}


# ------------------------------------------------------------------ inference / metrics
def nearest(S, cent, elig):
    dd = ((S[:, None, :] - cent[elig][None]) ** 2).sum(-1)
    return np.array(elig)[dd.argmin(1)]


def record_vote(pred, rec):
    out = pred.copy()
    for r in np.unique(rec):
        m = rec == r
        out[m] = np.bincount(pred[m]).argmax()          # ties -> smallest cluster index
    return out


def ev(pred, d, vmap, K):
    km = {q: d['known'][v] for q, v in vmap.items()}
    return evaluate_idx(pred, d['ye'], km, K, d['known'], d['unknown'])


def diag(la, ya, K, vmap, dmap):
    sizes = np.bincount(la, minlength=K)
    ne = [q for q in range(K) if sizes[q] > 0]
    maj = {q: int(np.bincount(ya[la == q], minlength=5).argmax()) for q in ne}
    return dict(purity=float(sum(np.bincount(ya[la == q], minlength=5).max() for q in ne) / len(ya)),
                match_correct=int(sum(maj[q] == v for q, v in vmap.items())),
                match_equals_D=int(vmap == dmap), sizes=sizes.tolist())


def imp1(pred, d, vmap):
    m = d['inst_e'] == 'impeller 1'
    p = pred[m]
    return dict(n=int(m.sum()), rec_unknown=float(np.mean([q not in vmap for q in p])),
                clusters={int(q): int(np.sum(p == q)) for q in np.unique(p)})


def check_imp1_label(d):
    m = d['inst_e'] == 'impeller 1'
    assert np.all(~np.isin(d['ye'][m], d['known']))


# ------------------------------------------------------------------ methods
def all_methods(Ss, Sa, Se, d, K, seed):
    """M0, M1, M1-chord, M2 (window / record) and their D, on given de-shifted inputs."""
    ya = d['ya']
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Sa)
    cent, la = km.cluster_centers_, km.labels_
    P = protos(Ss, d)
    elig = list(range(K))
    pe = nearest(Se, cent, elig)
    m0 = match_cos(cent, elig, P)
    m1, m1c, ident1 = match_energy(Sa, la, elig, P, seed)
    dm = match_D(la, ya, elig, d)
    res = {}
    for tag, vm in (('M0', m0), ('M1', m1), ('M1chord', m1c), ('D_M0M1', dm)):
        res[tag] = dict(eval=ev(pe, d, vm, K), diag=diag(la, ya, K, vm, dm), imp1=imp1(pe, d, vm))
    # M2
    la2 = record_vote(la, d['rec_a'])
    elig2 = [q for q in range(K) if np.any(la2 == q)]
    cent2 = np.zeros_like(cent)
    for q in elig2:
        cent2[q] = Sa[la2 == q].mean(0)
    m2, _, ident2 = match_energy(Sa, la2, elig2, P, seed)
    dm2 = match_D(la2, ya, elig2, d)
    pe2 = nearest(Se, cent2, elig2)
    pe2r = record_vote(pe2, d['rec_e'])
    for tag, vm in (('M2', m2), ('D_M2', dm2)):
        dg = diag(la2, ya, K, vm, dm2)
        dg['n_empty'] = K - len(elig2)
        dg['frac_reassigned'] = float(np.mean(la2 != la))
        res[tag + '_win'] = dict(eval=ev(pe2, d, vm, K), diag=dg, imp1=imp1(pe2, d, vm))
        res[tag + '_rec'] = dict(eval=ev(pe2r, d, vm, K), diag=dg, imp1=imp1(pe2r, d, vm))
    res['energy_identity_maxerr'] = max(ident1, ident2)
    return res


def k_rule(Ss, seed):
    sil = {}
    for K in KS_RULE:
        lbl = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(Ss)
        sil[K] = float(silhouette_score(Ss, lbl))
    Ks = max(sil, key=sil.get)              # dict order 3..9 -> ties keep smaller K
    return Ks, sil


# ------------------------------------------------------------------ encoder diagnosis
class TrainerNoRC(enc.Trainer):
    def step(self):
        lab, unl, unlp, tg, tgp = self.samp.draw()
        nl, nu = len(lab), len(unl)
        zs = self.enc(self.Xs[np.concatenate([lab, unl, unlp])], 0)
        self.enc(self.Xa[np.concatenate([tg, tgp])], 1)          # forward only: target BN running stats
        L = enc.supcon(zs[:nl], self.ylab[lab])
        self.opt.zero_grad()
        L.backward()
        self.opt.step()
        return float(L.detach())


def encoder_arm(d, seed, cls):
    t0 = time.time()
    tr = cls(d, seed)
    for _ in range(enc.STAGE1):
        tr.step()
    Zs, Za, Ze = enc.embed(tr.enc, d)
    Ss, Sa, Se = deshift(Zs, Za, Ze)
    r = all_methods(Ss, Sa, Se, d, 5, seed)
    return dict(M0=r['M0'], D=r['D_M0M1'], t=time.time() - t0)


def subset(d, cols):
    e = dict(d)
    for k in ('Xs', 'Xa', 'Xe'):
        e[k] = d[k][:, cols]
    return e


# ------------------------------------------------------------------ job
def job(args):
    sp, seed = args
    torch.set_num_threads(1)
    t0 = time.time()
    d = load(sp)
    check_imp1_label(d)
    out = dict(split=sp, seed=seed)
    Ss, Sa, Se = deshift(d['Xs'], d['Xa'], d['Xe'])
    Ks, sil = k_rule(Ss, seed)
    out['K_s'], out['K_t'], out['silhouette'] = Ks, Ks + 1, sil
    out['K5'] = all_methods(Ss, Sa, Se, d, 5, seed)
    out['Krule'] = all_methods(Ss, Sa, Se, d, Ks + 1, seed)
    out['t_nonenc'] = time.time() - t0
    # encoder diagnosis (K = 5)
    ds = subset(d, SHORT_COLS)
    a, b, c = deshift(ds['Xs'], ds['Xa'], ds['Xe'])
    r = all_methods(a, b, c, ds, 5, seed)
    out['short_M0'] = dict(M0=r['M0'], D=r['D_M0M1'])
    out['E_short'] = encoder_arm(ds, seed, enc.Trainer)
    out['E_full_noRC'] = encoder_arm(d, seed, TrainerNoRC)
    out['E_full'] = encoder_arm(d, seed, enc.Trainer)          # reproduction check vs enc-cs-v1 A|K5
    out['t_total'] = time.time() - t0
    os.makedirs(f'{OUT}/runs', exist_ok=True)
    json.dump(out, open(f'{OUT}/runs/{sp}_s{seed}.json', 'w'))
    return sp, seed, out['t_total']


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    import multiprocessing as mp
    todo = [(sp, s) for sp in SPL for s in SEEDS]
    t0 = time.time()
    with mp.get_context('fork').Pool(8) as pool:
        for sp, s, t in pool.imap_unordered(job, todo):
            print(f'{sp} seed {s} done in {t:.0f}s (wall {time.time() - t0:.0f}s)', flush=True)
    print('all done wall', round(time.time() - t0), 's', flush=True)
