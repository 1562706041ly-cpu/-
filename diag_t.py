"""T2-T6 (descriptive, dev data, labels for analysis only). Hand = X3 (v1 space); CNN = X+U encoder output after the
3rd round (z~, saved by r2u). T_adapt windows of true unknown classes unless stated.
T2: cross-record 5-NN accuracy (neighbours from other records) in hand / CNN / concat; T3: on windows hand gets wrong
(cross-record 5-NN majority), share CNN gets right, and reverse; T4: pairs of v1-style hand groups (on v2 unknown windows)
whose majority true class is the same vs different: energy / rho_s in hand and in CNN space;
T5: linear CKA hand vs CNN; T6: source-vs-target classifier accuracy on known classes (5-fold logistic regression)."""
import sys, json, glob, os, numpy as np
sys.path[:0] = ['/projects/sandbox/m1', '/projects/sandbox/ac-dev', '/projects/sandbox/mcc5', '/projects/sandbox/motor', '/projects/sandbox/hust']
from multiprocessing import get_context

def one(path):
    import run_m1 as M, t1_hand as T
    from common_ac import v33, v34
    from sklearn.neighbors import NearestNeighbors
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    b = os.path.basename(path)[:-7]; unit, s = b.rsplit('_s', 1); seed = int(s)
    z = np.load(path); d = M.load(unit)
    Hs, Ha, He = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    Cs, Ca = z['Zs'].astype(float), z['Za'].astype(float)
    n = lambda A: A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    Ka = n(np.concatenate([n(Ha), n(Ca)], 1))
    rec = T.records(unit); ya = d['ya']; mu = ~np.isin(ya, d['known'])
    out = dict(unit=unit, seed=seed)
    def xrec(X):
        Xm, y, r = X[mu], ya[mu], rec[mu]
        nb = NearestNeighbors(n_neighbors=min(80, len(Xm))).fit(Xm).kneighbors(Xm, return_distance=False)[:, 1:]
        pred, ok = np.full(len(Xm), -1), np.zeros(len(Xm), bool)
        for i, nn in enumerate(nb):
            o = [j for j in nn if r[j] != r[i]][:5]
            if len(o) == 5:
                ok[i] = True; v, c = np.unique(y[o], return_counts=True); pred[i] = v[c.argmax()]
        return pred, ok, y
    ph, okh, y = xrec(Ha); pc, okc, _ = xrec(Ca); pk, okk, _ = xrec(Ka)
    m = okh & okc & okk
    out['T2'] = dict(hand=float(np.mean(ph[m] == y[m])), cnn=float(np.mean(pc[m] == y[m])), concat=float(np.mean(pk[m] == y[m])), cover=float(m.mean()))
    hw, cw = (ph != y) & m, (pc != y) & m
    out['T3'] = dict(hand_wrong=float(hw.sum() / max(m.sum(), 1)), cnn_fix=float(np.mean(~cw[hw])) if hw.any() else float('nan'),
                     cnn_wrong=float(cw.sum() / max(m.sum(), 1)), hand_fix=float(np.mean(~hw[cw])) if cw.any() else float('nan'))
    Ua, g = z['Ua'], z['g_hand']
    groups = sorted(set(g.tolist()))
    if len(groups) >= 2:
        rng = np.random.default_rng(0); cap = lambda Y: Y[rng.choice(len(Y), min(300, len(Y)), replace=False)]
        rho_h, _ = v34.rho_source(Hs, d, seed); rho_c, _ = v34.rho_source(Cs, d, seed)
        maj = {q: np.bincount(ya[Ua][g == q], minlength=10).argmax() for q in groups}
        same, diff = [], []
        for i, a in enumerate(groups):
            for bq in groups[i + 1:]:
                ia, ib = Ua[g == a], Ua[g == bq]
                if maj[a] in d['known'] or maj[bq] in d['known']: continue
                v = (v33.energy(cap(Ha[ia]), cap(Ha[ib])) / rho_h, v33.energy(cap(Ca[ia]), cap(Ca[ib])) / rho_c)
                (same if maj[a] == maj[bq] else diff).append(v)
        out['T4'] = dict(n_same=len(same), n_diff=len(diff), same=np.mean(same, 0).tolist() if same else None, diff=np.mean(diff, 0).tolist() if diff else None)
    def cka(X, Y):
        X = X - X.mean(0); Y = Y - Y.mean(0)
        return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))
    out['T5'] = cka(Ha, Ca)
    ks, ka = np.isin(d['ys'], d['known']), np.isin(ya, d['known'])
    rs = np.random.default_rng(seed); i_s = rs.choice(np.where(ks)[0], min(600, ks.sum()), replace=False); i_a = rs.choice(np.where(ka)[0], min(600, ka.sum()), replace=False)
    lab = np.r_[np.zeros(len(i_s)), np.ones(len(i_a))]
    lr = lambda S, A: float(cross_val_score(LogisticRegression(max_iter=2000), np.r_[S[i_s], A[i_a]], lab, cv=5).mean())
    out['T6'] = dict(hand=lr(Hs, Ha), cnn=lr(Cs, Ca))
    return out

if __name__ == '__main__':
    P = sorted(glob.glob('/projects/sandbox/r2/feat_u/*_XU.npz'))
    with get_context('spawn').Pool(6) as p:
        R = p.map(one, P)
    json.dump(R, open('/projects/sandbox/r2/diag_t.json', 'w'), default=float)
    DS = {'pump': '100to', 'motor': '2000to', 'gearM': 'g3000to', 'hust': 'h40to'}
    for k, pf in DS.items():
        S = [o for o in R if o['unit'].startswith(pf)]
        T4s = [o['T4'] for o in S if o.get('T4') and o['T4']['same']]; T4d = [o['T4'] for o in S if o.get('T4') and o['T4']['diff']]
        print(f"{k}: T2 hand {np.mean([o['T2']['hand'] for o in S]):.3f} cnn {np.mean([o['T2']['cnn'] for o in S]):.3f} concat {np.mean([o['T2']['concat'] for o in S]):.3f} cover {np.mean([o['T2']['cover'] for o in S]):.2f} | "
              f"T3 hand wrong {np.mean([o['T3']['hand_wrong'] for o in S]):.3f} cnn fixes {np.nanmean([o['T3']['cnn_fix'] for o in S]):.2f} ; cnn wrong {np.mean([o['T3']['cnn_wrong'] for o in S]):.3f} hand fixes {np.nanmean([o['T3']['hand_fix'] for o in S]):.2f} | "
              f"T4 same-class pairs (hand/cnn) {np.mean([o['same'] for o in T4s], 0).round(2) if T4s else '-'} (runs {len(T4s)}), diff-class {np.mean([o['diff'] for o in T4d], 0).round(2) if T4d else '-'} | "
              f"T5 CKA {np.mean([o['T5'] for o in S]):.2f} | T6 domain acc hand {np.mean([o['T6']['hand'] for o in S]):.2f} cnn {np.mean([o['T6']['cnn'] for o in S]):.2f}")
