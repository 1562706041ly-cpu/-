"""Descriptive (dev data, labels only for analysis):
(R) independent records per known class in the source (labelled windows) and per true unknown class in T_adapt;
(T4b) pair-level: every pair of v2-unknown hand groups whose majority true classes are both unknown; label same/diff;
      distance / rho_s in hand and in X+U CNN space -> per run AUROC (needs >=1 same and >=1 diff), pooled AUROC per
      dataset, share same<1 and diff>1 (calibration at rho_s);
(T2b) cross-record 5-NN with neighbours searched over ALL other-record windows (no 80-neighbour cap)."""
import sys, json, glob, os, numpy as np
sys.path[:0] = ['/projects/sandbox/m1', '/projects/sandbox/ac-dev', '/projects/sandbox/mcc5', '/projects/sandbox/motor', '/projects/sandbox/hust']
from multiprocessing import get_context

def srcrec(unit):
    if unit.startswith('100to'):
        t, sp = unit.split('_', 1)
        p = f'/projects/sandbox/data-cs-v1/splits/cs_{sp}.npz' if t == '100to50' else f'/projects/sandbox/data-cs75-v1/splits/cs75_{sp}.npz'
        s = np.load(p, allow_pickle=True); return np.asarray(s['meta_src']['record'])
    if unit.startswith('2000to'):
        import data_motor as D; D.UNSEALED['ok'] = True; t, sp = unit.split('_'); b = D.build(sp, int(t[6:]))
    elif unit.startswith('g3000to'):
        import data_m as D; D.UNSEALED['ok'] = True; t, sp = unit.split('_'); b = D.build(sp, int(t[7:]))
    else:
        import data_hust as D; D.UNSEALED['ok'] = True; t, sp = unit.split('_'); b = D.build(sp, int(t[5:]))
    return b['meta']['record'][b['si']]

def one(path):
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        import run_m1 as M, t1_hand as T
    from common_ac import v33, v34
    from scipy.spatial.distance import cdist
    b = os.path.basename(path)[:-7]; unit, s = b.rsplit('_s', 1); seed = int(s)
    z = np.load(path); d = M.load(unit)
    Hs, Ha, _ = v33.deshift(d['Xs'], d['Xa'], d['Xe']); Cs, Ca = z['Zs'].astype(float), z['Za'].astype(float)
    ya = d['ya']; rec = T.records(unit); rs = srcrec(unit)
    out = dict(unit=unit, seed=seed)
    out['R'] = dict(src_lab={int(c): len(set(rs[d['lab'] & (d['ys'] == c)])) for c in d['known']},
                    tgt_unk={int(u): len(set(rec[ya == u])) for u in d['unknown']})
    Ua, g = z['Ua'], z['g_hand']; G = sorted(set(g.tolist()))
    rng = np.random.default_rng(0); cap = lambda Y: Y[rng.choice(len(Y), min(300, len(Y)), replace=False)]
    rho_h, _ = v34.rho_source(Hs, d, seed); rho_c, _ = v34.rho_source(Cs, d, seed)
    maj = {q: int(np.bincount(ya[Ua][g == q], minlength=10).argmax()) for q in G}
    pairs = []
    for i, a in enumerate(G):
        for bq in G[i + 1:]:
            if maj[a] in d['known'] or maj[bq] in d['known']: continue
            ia, ib = Ua[g == a], Ua[g == bq]
            pairs.append((int(maj[a] == maj[bq]), v33.energy(cap(Ha[ia]), cap(Ha[ib])) / rho_h, v33.energy(cap(Ca[ia]), cap(Ca[ib])) / rho_c))
    out['pairs'] = pairs
    mu = ~np.isin(ya, d['known'])
    def t2(X):
        Xm, y, r = X[mu], ya[mu], rec[mu]
        D = cdist(Xm, Xm); D[r[:, None] == r[None, :]] = np.inf
        o = np.argsort(D, 1)[:, :5]; ok = np.isfinite(D[np.arange(len(Xm))[:, None], o]).all(1)
        pred = np.array([np.bincount(y[k]).argmax() for k in o])
        return float(np.mean(pred[ok] == y[ok])), float(ok.mean())
    out['T2b'] = dict(hand=t2(Ha), cnn=t2(Ca))
    return out

def auroc(lab, sc):   # score: lower distance = more likely same
    lab = np.asarray(lab); sc = np.asarray(sc); p, n = sc[lab == 1], sc[lab == 0]
    if not len(p) or not len(n): return np.nan
    return float(np.mean((p[:, None] < n[None, :]) + 0.5 * (p[:, None] == n[None, :])))

if __name__ == '__main__':
    P = sorted(glob.glob('/projects/sandbox/r2/feat_u/*_XU.npz'))
    with get_context('spawn').Pool(6) as p:
        R = p.map(one, P)
    json.dump(R, open('/projects/sandbox/r2/diag_t4b.json', 'w'), default=float)
    DS = {'pump': '100to', 'motor': '2000to', 'gearM': 'g3000to', 'hust': 'h40to'}
    for k, pf in DS.items():
        S = [o for o in R if o['unit'].startswith(pf)]
        sl = [v for o in S for v in o['R']['src_lab'].values()]; tu = [v for o in S for v in o['R']['tgt_unk'].values()]
        L = [x for o in S for x in o['pairs']]; lab = [x[0] for x in L]
        ra = [(auroc([x[0] for x in o['pairs']], [x[1] for x in o['pairs']]), auroc([x[0] for x in o['pairs']], [x[2] for x in o['pairs']])) for o in S]
        ra = np.array([r for r in ra if np.isfinite(r).all()])
        sm = np.array([x for x in L if x[0] == 1]); df = np.array([x for x in L if x[0] == 0])
        cal = lambda j: (np.mean(sm[:, j] < 1) if len(sm) else np.nan, np.mean(df[:, j] > 1) if len(df) else np.nan)
        print(f"{k}: records src-labelled/class min-med-max {min(sl)}/{int(np.median(sl))}/{max(sl)}, tgt unknown/class {min(tu)}/{int(np.median(tu))}/{max(tu)} | "
              f"pairs same {len(sm)} diff {len(df)} | pooled AUROC hand {auroc(lab, [x[1] for x in L]):.2f} cnn {auroc(lab, [x[2] for x in L]):.2f} | "
              f"per-run AUROC (n={len(ra)}) hand {np.mean(ra[:, 0]) if len(ra) else np.nan:.2f} cnn {np.mean(ra[:, 1]) if len(ra) else np.nan:.2f}, cnn>hand {np.mean(ra[:, 1] > ra[:, 0]) if len(ra) else np.nan:.2f} | "
              f"calib (same<rho, diff>rho) hand {cal(1)[0]:.2f}/{cal(1)[1]:.2f} cnn {cal(2)[0]:.2f}/{cal(2)[1]:.2f} | "
              f"T2b hand {np.mean([o['T2b']['hand'][0] for o in S]):.3f} cnn {np.mean([o['T2b']['cnn'][0] for o in S]):.3f} cover {np.mean([o['T2b']['hand'][1] for o in S]):.2f}")
