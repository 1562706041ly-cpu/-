"""mcc5-dev-B (register_mcc5_dev_b.md): optimised-v3 candidate arms K, G, W, KG on top of frozen v3 (v110 RL-1 + v91.sr).
Frozen files are only imported. sr_opt(gate=False, whole=False) reproduces v91.sr exactly (asserted in every run).
Extra random draws (gate / whole-cluster energies) use separate generators, so the frozen draw sequence is unchanged."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
for p in ('/projects/sandbox/v41r-cs', '/projects/sandbox/v110', '/projects/sandbox/v91', '/projects/sandbox/mcc5'):
    sys.path.insert(0, p)
import v41                                                     # noqa: E402
import v91                                                     # noqa: E402
from v41 import v40, v33, v34, torch                           # noqa: E402
from sklearn.cluster import KMeans                             # noqa: E402

ARMS = {'K': dict(keep=True, gate=False, whole=False), 'G': dict(keep=False, gate=True, whole=False),
        'W': dict(keep=False, gate=False, whole=True), 'KG': dict(keep=True, gate=True, whole=False)}


def sr_opt(S3, d, res, info, seed, gate=False, whole=False):
    """= v91.sr with two optional rules. gate: a half is suspicious only if E(half0, half1) > rho_s.
    whole: for each known class c with >= 2 clusters, anchor j* = argmin_j E(j, S_c); cluster j != j* with
    E(j, j*) > rho_s -> its units become unknown (anchor never). Returns pa2, changed (T_adapt only)."""
    Ss, Sa, Se = S3
    known = d['known']
    pa, la, cent = info['pa'], info['la'], info['cent']
    t, _, _ = v34.otsu_split(np.asarray(res['diag']['e'], float))
    rho, _ = v34.rho_source(Ss, d, seed)
    rng = np.random.default_rng(seed)
    rng_x = np.random.default_rng([seed, 7])
    subx = lambda r: r if len(r) <= v34.NSUB else rng_x.choice(r, v34.NSUB, replace=False)
    P = {c: Ss[d['lab'] & (d['ys'] == c)] for c in known}
    units = []
    units_of_q = {}
    for q in range(len(cent)):
        rows = np.where(la == q)[0]
        if len(rows) == 0:
            continue
        c = int(pa[rows[0]])
        if c >= 100 or len(rows) < 4:
            units.append([rows, None if c >= 100 else c, cent[q]]); units_of_q[q] = [len(units) - 1]; continue
        km = KMeans(2, n_init=10, random_state=seed).fit(Sa[rows])
        hu = []
        hrs = []
        for h in (0, 1):
            hr = rows[km.labels_ == h]
            sub = hr if len(hr) <= v34.NSUB else rng.choice(hr, v34.NSUB, replace=False)
            E = v33.energy(Sa[sub], P[c])
            units.append([hr, c, km.cluster_centers_[h], np.log(max(E, v34.EPS)) > t, E])
            hu.append(len(units) - 1); hrs.append(hr)
        if gate and v33.energy(Sa[subx(hrs[0])], Sa[subx(hrs[1])]) <= rho:
            for i in hu:
                units[i][3] = False
        units_of_q[q] = hu
    n_whole = 0
    if whole:
        for c in known:
            Q = [q for q in units_of_q if int(pa[np.where(la == q)[0][0]]) == c]
            if len(Q) < 2:
                continue
            sub = {q: Sa[subx(np.where(la == q)[0])] for q in Q}
            Ec = {q: v33.energy(sub[q], P[c]) for q in Q}
            js = min(Q, key=lambda q: (Ec[q], q))
            for q in Q:
                if q != js and v33.energy(sub[q], sub[js]) > rho:
                    n_whole += 1
                    for i in units_of_q[q]:
                        if len(units[i]) > 3:
                            units[i][3] = True
                        else:
                            units[i][1] = None
    for c in known:                # guard (= v91.sr)
        cu = [i for i, u in enumerate(units) if u[1] == c]
        if cu and all(len(units[i]) > 3 and units[i][3] for i in cu):
            units[min(cu, key=lambda i: units[i][4])][3] = False
    for u in units:
        if len(u) > 3 and u[3]:
            u[1] = None
    unk = [i for i, u in enumerate(units) if u[1] is None]
    sub = []
    for i in range(len(units)):
        r = units[i][0]
        sub.append(Sa[r if len(r) <= v34.NSUB else rng.choice(r, v34.NSUB, replace=False)])
    g, _ = v34.merge_unknown(unk, sub, rho)
    lab = {i: (units[i][1] if units[i][1] is not None else 100 + g[i]) for i in range(len(units))}
    pa2 = np.empty(len(pa), np.int64)
    for i, u in enumerate(units):
        pa2[u[0]] = lab[i]
    changed = (pa2 >= 100) & (pa < 100)
    return pa2, changed, n_whole


def keep_rule(pa_new, ch1, pa1):
    """Round-1-corrected windows stay unknown: group by their round-1 label; label = most frequent unknown label of
    the new decision among the group's windows (ties -> smallest); none -> a new unknown label."""
    out = pa_new.copy()
    nxt = max([100] + [int(v) + 1 for v in pa_new if v >= 100])
    for g1 in sorted(set(int(v) for v in pa1[ch1])):
        m = ch1 & (pa1 == g1)
        u = pa_new[m][pa_new[m] >= 100]
        if len(u):
            vals, cnt = np.unique(u, return_counts=True)
            lbl = int(vals[np.argmax(cnt)])
        else:
            lbl, nxt = nxt, nxt + 1
        out[m & (pa_new < 100)] = lbl
    return out


def run_job(sp, seed, arm, d):
    cfg = ARMS[arm]
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    isk = np.isin(d['ya'], d['known'])
    res0, _, info0 = v41.method_v1_full(*X3, d, seed)
    w0 = v41.confidence(X3[1], info0['cent'])
    Xs_t, Xa_t = (torch.as_tensor(np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa']))
    torch.manual_seed(seed)
    enc, head = v40.MLP(d['Xs'].shape[1]), v40.proj_head()
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
    res, info, w, S3 = res0, info0, w0, X3
    rounds, ch1, pa1 = [], None, None
    for rnd in range(1, v41.ROUNDS + 1):
        pa = info['pa']; st = {}
        if rnd == 1:
            pa2, ch, nw = sr_opt(S3, d, res, info, seed, cfg['gate'], cfg['whole'])
            ref, _, _, chref = v91.sr(S3, d, res, info, seed)
            if not (cfg['gate'] or cfg['whole']):
                assert np.array_equal(pa2, ref) and np.array_equal(ch, chref)
            ch1, pa1 = ch, pa2
            st = dict(n_whole=nw, same_as_v3=bool(np.array_equal(pa2, ref)))
        elif cfg['keep']:
            pa2 = keep_rule(pa, ch1, pa1)
            ch = (pa2 >= 100) & (pa < 100)
        else:
            pa2, ch = pa, np.zeros(len(pa), bool)
        sel = w >= np.median(w)
        nnl = v41.nearest_label(S3[0], S3[1], d, pa2)
        v41.train_round(enc, head, opt, d, Xs_t, Xa_t, pa2, w, sel, nnl, False)
        Z = [v40.embed(enc, np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa'], d['Xe'])]
        S3 = v40.concat(X3, v40.ztilde(*Z))
        res, final, info = v41.method_v1_full(*S3, d, seed)
        rounds.append(dict(eval=res['eval'], changed_frac=float(ch.mean()), n_changed=int(ch.sum()),
                           n_changed_true_unknown=int((ch & ~isk).sum()),
                           changed_true_unknown=float((~isk[ch]).mean()) if ch.any() else float('nan'), **st))
        w = v41.confidence(S3[1], info['cent'])
    return dict(rounds=rounds, final_eval=rounds[-1]['eval'])


OUT = '/projects/sandbox/mcc5/dev_b/runs'


def job(a):
    sp, seed = a
    torch.set_num_threads(1)
    import data_mcc5 as D
    v33.load = D.load
    d = D.load(sp)
    t0 = time.time()
    out = dict(split=sp, seed=seed)
    for arm in ARMS:
        out[arm] = run_job(sp, seed, arm, d)
    out['t'] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f'{OUT}/{sp}_s{seed}.json', 'w'), default=float)
    return sp, seed, round(out['t'])


if __name__ == '__main__':
    import multiprocessing as mp
    sys.path.insert(0, '/projects/sandbox/mcc5')
    import data_mcc5 as D
    todo = [(sp, s) for sp in D.SPL for s in range(10)]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/{x[0]}_s{x[1]}.json')]
    print('todo', len(todo), time.strftime('%H:%M:%S'), flush=True)
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            print(*r, time.strftime('%H:%M:%S'), flush=True)
