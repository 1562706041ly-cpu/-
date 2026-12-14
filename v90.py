"""v9.0 (design-v3/addendum_v9_0.md): physics-consistency check (PHY) and within-cluster split check (SPLIT) on the
training windows of method v2. Read-only imports of the frozen code."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v41r-cs')
import v41                                                     # noqa: E402
from v41 import v40, v33, v34, EV, torch                       # noqa: E402
from sklearn.cluster import KMeans                             # noqa: E402

IND = {'C1': [f'e1_k1_{b}_{c}' for b in ('kg', 'iso') for c in ('ch1', 'ch2')],
       'C2': [f'e2_k1_{b}_{c}' for b in ('kg', 'iso') for c in ('ch1', 'ch2')],
       'C3': ['g1_motorHV']}


def phi_values(sp):
    """phi for source and T_adapt rows (same order as v33.load)."""
    import baseline as BL
    from common import SPLITS, assert_allowed
    s = np.load(assert_allowed(f'{SPLITS}/cs_{sp}.npz'))
    si, ti, part = s['meta_src']['pool_index'], s['meta_tgt']['pool_index'], s['part_tgt']
    cols = [BL.names.index(n) for n in IND[sp[:2]]]
    phi = np.log(BL.F_all[:, cols]).mean(1)
    return phi[si], phi[ti[part == 0]]


def phy_pass(d, phi_s, phi_a, pa, la):
    known = d['known']
    mH = np.median(phi_s[d['lab'] & (d['ys'] == known[0])])
    mF = np.median(phi_s[d['lab'] & (d['ys'] == known[1])])
    tau, sgn = 0.5 * (mH + mF), np.sign(mF - mH)
    ok = np.ones(len(pa), bool)
    for q in np.unique(la):
        m = la == q
        c = int(pa[m][0])
        if c >= 100:
            continue
        side = sgn * (np.median(phi_a[m]) - tau)
        if (c == known[1] and side <= 0) or (c == known[0] and side >= 0):
            ok[m] = False
    return ok


def split_pass(d, S3, res, pa, la, seed):
    Ss, Sa = S3[0], S3[1]
    t, _, _ = v34.otsu_split(np.asarray(res['diag']['e'], float))
    rng = np.random.default_rng(seed)
    ok = np.ones(len(pa), bool)
    for q in np.unique(la):
        idx = np.where(la == q)[0]
        c = int(pa[idx[0]])
        if c >= 100 or len(idx) < 4:
            continue
        P = Ss[d['lab'] & (d['ys'] == c)]
        lab = KMeans(2, n_init=10, random_state=seed).fit(Sa[idx]).labels_
        for h in (0, 1):
            hi = idx[lab == h]
            sub = hi if len(hi) <= v34.NSUB else rng.choice(hi, v34.NSUB, replace=False)
            if np.log(max(v33.energy(Sa[sub], P), v34.EPS)) > t:
                ok[hi] = False
    return ok


def run_job(sp, seed, arms):
    d = v33.load(sp)
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    phi_s, phi_a = phi_values(sp)
    assert len(phi_a) == len(d['ya'])
    out, preds = dict(split=sp, seed=seed), {}
    res0, final0, info0 = v41.method_v1_full(*X3, d, seed)
    w0 = v41.confidence(X3[1], info0['cent'])
    out['round0'] = res0['eval']
    Xs_t, Xa_t = (torch.as_tensor(np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa']))
    for arm in arms:
        torch.manual_seed(seed)
        enc, head = v40.MLP(d['Xs'].shape[1]), v40.proj_head()
        opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
        res, info, w, S3 = res0, info0, w0, X3
        rounds = []
        for rnd in range(1, v41.ROUNDS + 1):
            pa, la = info['pa'], info['la']
            sel = w >= np.median(w)
            if arm == 'PHY':
                ok = phy_pass(d, phi_s, phi_a, pa, la)
            elif arm == 'SPLIT':
                ok = split_pass(d, S3, res, pa, la, seed)
            else:
                ok = np.ones(len(pa), bool)
            keep = sel & ok
            rem = sel & ~ok
            wrong = (np.where(np.isin(d['ya'], d['known']), pa != d['ya'], pa < 100))   # diagnostics only
            nnl = v41.nearest_label(S3[0], S3[1], d, pa)
            v41.train_round(enc, head, opt, d, Xs_t, Xa_t, pa, w, keep, nnl, False)
            Z = [v40.embed(enc, np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa'], d['Xe'])]
            S3 = v40.concat(X3, v40.ztilde(*Z))
            res, final, info = v41.method_v1_full(*S3, d, seed)
            rounds.append(dict(eval=res['eval'], removed_frac=float(rem.sum() / max(sel.sum(), 1)),
                               removed_wrong=float(wrong[rem].mean()) if rem.any() else float('nan'),
                               sel_wrong=float(wrong[sel].mean()), kept_wrong=float(wrong[keep].mean())))
            preds[f'{arm}_r{rnd}_final'] = final
            w = v41.confidence(S3[1], info['cent'])
        out[arm] = dict(rounds=rounds, final_eval=rounds[-1]['eval'])
    return out, preds


def job(a):
    sp, seed, arms, od = a
    torch.set_num_threads(1)
    t0 = time.time()
    out, preds = run_job(sp, seed, arms)
    out['t'] = time.time() - t0
    os.makedirs(od, exist_ok=True)
    np.savez_compressed(f'{od}/{sp}_s{seed}_preds.npz', **preds)
    json.dump(out, open(f'{od}/{sp}_s{seed}.json', 'w'), default=float)
    return sp, seed, round(out['t'])


if __name__ == '__main__':
    import multiprocessing as mp
    if sys.argv[1] == 'check':
        od = '/projects/sandbox/v90/check'; todo = [(sp, 0, ('V2',), od) for sp in EV.SPL]
    else:
        od = '/projects/sandbox/v90/runs'; todo = [(sp, s, ('PHY', 'SPLIT'), od) for sp in EV.SPL for s in range(10)]
    todo = [x for x in todo if not os.path.exists(f'{x[3]}/{x[0]}_s{x[1]}.json')]
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            print(*r, flush=True)
