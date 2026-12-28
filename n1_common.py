"""N1 shared evaluation (sandbox and local identical). Frozen v1 pieces come from ab_frozen.py (verbatim copies).
The F0 decision is NOT recomputed: la / pe / ot / sub indices are read from the delivered units file."""
import numpy as np
from sklearn.metrics import adjusted_rand_score
import ab_frozen as AF

K = AF.K

def sub_idx(la, seed):
    """index version of AF.subsamples (same rng draws)."""
    rng = np.random.default_rng(seed); out = []
    for q in range(K):
        ix = np.where(la == q)[0]
        if len(ix) > AF.NSUB: ix = rng.choice(ix, AF.NSUB, replace=False)
        out.append(ix)
    return out

def dmini(u):
    return dict(known=list(u['known']), lab=u['lab'], ys=u['ys'])

def merge_in(Ss, Sa, u, f):
    """f: F0 record (la, pe, ot, U, sub, final_f0). Returns final T_eval labels and number of unknown categories."""
    sub = [Sa[ix] for ix in f['sub']]
    rho, _ = AF.rho_source(Ss, dmini(u), int(f['seed']))
    g, _ = AF.merge_unknown(list(f['U']), sub, rho)
    known, ot = list(u['known']), f['ot']
    final = np.array([known[ot[int(q)]] if int(q) in ot else 100 + g[int(q)] for q in f['pe']], np.int64)
    f0 = f['final_f0']
    assert np.array_equal(np.where(final < 100, final, -1), np.where(f0 < 100, f0, -1)), 'decision changed'
    return final, len(set(g.values())), rho

def evaluate(final, n_unk, u):
    e = AF.metrics(final, u['ye'], list(u['known']), list(u['unknown']), n_unk)
    o = {m: float(e[m]) for m in ('H', 'acc_known', 'rec_unknown', 'acc_unknown_clu', 'nmi')}
    o['ari'] = float(adjusted_rand_score(u['ye'], final)); o['n_unk'] = int(n_unk); o['kerr'] = abs(int(n_unk) - 3)
    o['clu_cond'] = o['acc_unknown_clu'] / o['rec_unknown'] if o['rec_unknown'] > 0 else None
    return o

def scale_diag(Ss, Sa, u, f, rho):
    """E/rho for pre-merge F0 unknown clusters (same clusters, same sub-sample indices in every space)."""
    ya = u['ya']; mode = {}
    for q in f['U']:
        lab, cnt = np.unique(ya[f['la'] == q], return_counts=True)
        mode[q] = None if len(cnt) == 0 or (cnt == cnt.max()).sum() > 1 else int(lab[cnt.argmax()])
    same, diff = [], []
    U = sorted(f['U'])
    for a in range(len(U)):
        for b in range(a + 1, len(U)):
            p, q = U[a], U[b]
            if mode[p] is None or mode[q] is None: continue
            r = AF.energy(Sa[f['sub'][p]], Sa[f['sub'][q]]) / rho
            (same if mode[p] == mode[q] else diff).append(r)
    md = lambda x: float(np.median(x)) if x else None
    fr = lambda x: float(np.mean(np.array(x) < 1)) if x else None
    return dict(rho=float(rho), n_same=len(same), n_diff=len(diff), med_same=md(same), med_diff=md(diff),
                frac_same_lt1=fr(same), frac_diff_lt1=fr(diff))

def auroc_cross(Sa, u, f, seed_key):
    """P3-B definition: cross-group pairs among F0-rejected T_adapt windows, cosine similarity vs same true class."""
    from scipy.stats import rankdata
    rej = f['pa'] >= 100
    if rej.sum() < 2: return None
    S, y, g = Sa[rej], u['ya'][rej], f['pa'][rej]
    iu = np.triu_indices(len(y), 1); cg = g[iu[0]] != g[iu[1]]; ci = np.where(cg)[0]
    if len(ci) == 0: return None
    if len(ci) > 200000: ci = np.random.default_rng(seed_key).choice(ci, 200000, replace=False)
    a, b = iu[0][ci], iu[1][ci]; t = y[a] == y[b]; s = (S @ S.T)[a, b]   # Gram matrix: avoids (pairs x dim) arrays
    n1, n0 = t.sum(), (~t).sum()
    if n1 == 0 or n0 == 0: return None
    r = rankdata(s); return float((r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def full_eval(Ss, Sa, Se, u, f, seed_key):
    """Ss/Sa/Se: raw embeddings or views; deshift applied here (as v1)."""
    S = AF.deshift(Ss, Sa, Se)
    final, n_unk, rho = merge_in(S[0], S[1], u, f)
    o = evaluate(final, n_unk, u)
    o['scale'] = scale_diag(S[0], S[1], u, f, rho)
    o['auroc_cross'] = auroc_cross(S[1], u, f, seed_key)
    return o, final

# ------------------------------------------------------------------ data package
def load_units(path):
    with np.load(path) as zz:
        z = {k: zz[k] for k in zz.files}
    return z, [str(u) for u in z['units']]

def unit_rec(z, unit):
    g = lambda k: z[f'{unit}|{k}']
    return dict(task=str(g('task')), pos_s=g('pos_s'), pos_a=g('pos_a'), pos_e=g('pos_e'), ys=g('ys'), lab=g('lab'),
                ya=g('ya'), ye=g('ye'), known=[int(c) for c in g('known')], unknown=[int(c) for c in g('unknown')],
                hand_a=g('hand_a'))

def f0_rec(z, unit, seed):
    g = lambda k: z[f'{unit}|s{seed}_{k}']
    la, otv, off, sub = g('la').astype(np.int64), g('ot'), g('suboff'), g('sub')
    ot = {q: int(c) for q, c in enumerate(otv) if c >= 0}
    return dict(seed=seed, la=la, pe=g('pe').astype(np.int64), ot=ot, U=[q for q in range(K) if q not in ot],
                pa=g('pa').astype(np.int64), final_f0=g('final').astype(np.int64),
                sub=[sub[off[q]:off[q + 1]] for q in range(K)])

def oe_views(X, u):
    """P3 M-OE: OS / EOS blocks deshifted separately, concatenated / sqrt(2)."""
    C = X.shape[1] // 2
    part = lambda Y, p: Y[u[f'pos_{p}']].astype(np.float64)
    OS = AF.deshift(*(part(X, p)[:, :C].reshape(len(u[f'pos_{p}']), -1) for p in 'sae'))
    ES = AF.deshift(*(part(X, p)[:, C:].reshape(len(u[f'pos_{p}']), -1) for p in 'sae'))
    return tuple(np.hstack([o, e]) / np.sqrt(2) for o, e in zip(OS, ES))
