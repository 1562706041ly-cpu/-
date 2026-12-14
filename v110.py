"""v11.0 (design-v3/addendum_v11_0.md): pseudo-label correction with purity condition (SRP) and first-round-only relabelling."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v41r-cs')
sys.path.insert(0, '/projects/sandbox/v91')
import v41                                                     # noqa: E402
import v91                                                     # noqa: E402
from v41 import v40, v33, v34, EV, torch                       # noqa: E402
from sklearn.cluster import KMeans                             # noqa: E402

ARMS = {'RL-P': ('P', (1, 2, 3)), 'RL-1': ('S', (1,)), 'RL-P1': ('P', (1,))}


def srp(S3, d, res, info, seed):
    Ss, Sa = S3[0], S3[1]
    known = d['known']
    pa, la = info['pa'], info['la']
    t, _, _ = v34.otsu_split(np.asarray(res['diag']['e'], float))
    rho, _ = v34.rho_source(Ss, d, seed)
    rng = np.random.default_rng(seed)
    sub = lambda r: r if len(r) <= v34.NSUB else rng.choice(r, v34.NSUB, replace=False)
    P = {c: Ss[d['lab'] & (d['ys'] == c)] for c in known}
    groups = {int(g): Sa[sub(np.where(pa == g)[0])] for g in sorted(set(int(x) for x in pa if x >= 100))}
    pa2 = pa.copy()
    halves = {c: [] for c in known}
    n_sus = n_pass = 0
    for q in np.unique(la):
        rows = np.where(la == q)[0]
        c = int(pa[rows[0]])
        if c >= 100 or len(rows) < 4:
            continue
        lab = KMeans(2, n_init=10, random_state=seed).fit(Sa[rows]).labels_
        for h in (0, 1):
            hr = rows[lab == h]
            Ec = v33.energy(Sa[sub(hr)], P[c])
            moved = False
            if np.log(max(Ec, v34.EPS)) > t and groups:
                n_sus += 1
                hs = Sa[sub(hr)]
                Eu = {g: v33.energy(hs, G) for g, G in groups.items()}
                g = min(Eu, key=Eu.get)
                if Eu[g] < rho:
                    pa2[hr] = g; moved = True; n_pass += 1
            halves[c].append((hr, Ec, moved))
    for c in known:
        hv = halves[c]
        if hv and all(m for _, _, m in hv):
            hr = min(hv, key=lambda x: x[1])[0]
            pa2[hr] = c
    changed = (pa2 >= 100) & (pa < 100)
    return pa2, changed, dict(n_suspicious=n_sus, n_pass=n_pass)


def run_job(sp, seed, arms):
    d = v33.load(sp)
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    isk = np.isin(d['ya'], d['known'])
    out = dict(split=sp, seed=seed)
    res0, final0, info0 = v41.method_v1_full(*X3, d, seed)
    out['round0'] = res0['eval']
    w0 = v41.confidence(X3[1], info0['cent'])
    Xs_t, Xa_t = (torch.as_tensor(np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa']))
    for arm in arms:
        kind, rr = ARMS[arm]
        torch.manual_seed(seed)
        enc, head = v40.MLP(d['Xs'].shape[1]), v40.proj_head()
        opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
        res, info, w, S3 = res0, info0, w0, X3
        rounds = []
        for rnd in range(1, v41.ROUNDS + 1):
            pa = info['pa']; st = {}
            if rnd in rr:
                if kind == 'P':
                    pa2, ch, st = srp(S3, d, res, info, seed)
                else:
                    pa2, _, _, ch = v91.sr(S3, d, res, info, seed)
            else:
                pa2, ch = pa, np.zeros(len(pa), bool)
            sel = w >= np.median(w)
            nnl = v41.nearest_label(S3[0], S3[1], d, pa2)
            v41.train_round(enc, head, opt, d, Xs_t, Xa_t, pa2, w, sel, nnl, False)
            Z = [v40.embed(enc, np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa'], d['Xe'])]
            S3 = v40.concat(X3, v40.ztilde(*Z))
            res, final, info = v41.method_v1_full(*S3, d, seed)
            rounds.append(dict(eval=res['eval'], changed_frac=float(ch.mean()),
                               changed_true_unknown=float((~isk[ch]).mean()) if ch.any() else float('nan'), **st))
            w = v41.confidence(S3[1], info['cent'])
        out[arm] = dict(rounds=rounds, final_eval=rounds[-1]['eval'])
    return out


def job(a):
    sp, seed = a
    torch.set_num_threads(1)
    t0 = time.time()
    out = run_job(sp, seed, tuple(ARMS))
    out['t'] = time.time() - t0
    os.makedirs('/projects/sandbox/v110/runs', exist_ok=True)
    json.dump(out, open(f'/projects/sandbox/v110/runs/{sp}_s{seed}.json', 'w'), default=float)
    return sp, seed, round(out['t'])


if __name__ == '__main__':
    import multiprocessing as mp
    todo = [(sp, s) for sp in EV.SPL for s in range(10)]
    todo = [x for x in todo if not os.path.exists(f'/projects/sandbox/v110/runs/{x[0]}_s{x[1]}.json')]
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            print(*r, flush=True)
