"""ac-dev common code (register_ac_motor.md sections 2, 3). Frozen modules are imported read-only.

load_task(task, sp)       : the frozen loader of each centrifugal task (100to50: v33.load, 100to75: run75.load75,
                            the 4 mt tasks: run_mt.loadmt) -> d (per-domain standardised features).
subset_target(d, keep)    : keep only the target classes in `keep`; target re-standardised on the kept T_adapt windows
                            (the loaders standardise the target on T_adapt; re-standardising the standardised columns
                            on the subset equals standardising the raw columns on the subset, up to float rounding).
method_C_full             : = method_orig with step 4 of match_OT ("always keep one unknown cluster") replaced by
                            the C test (register 3.1). Same outputs.
method_orig               : = v41.method_v1_full (frozen decision), without its NaN-unsafe internal assert.
run_v2(d, seed, decide)   : = v41.run_job restricted to arm PL-cat (method v2), with the decision function as argument.
                            run_v2(d, seed, v41.method_v1_full) reproduces v41.run_job (checked in smoke_ac.py).
metrics(final, ye, known, unknown, n_unk) : evaluate_final when the target has unknown windows, plus closed-set
                            quantities (false rejection, known accuracy, 'no unknown' output) in every scenario.
"""
import os, sys, time
import numpy as np
sys.dont_write_bytecode = True
for p in ('/projects/sandbox/v41r-cs', '/projects/sandbox/confirm75', '/projects/sandbox/feat-cs-v1',
          '/projects/sandbox/data-cs-mt'):
    if p not in sys.path:
        sys.path.insert(0, p)
import v41                                                     # noqa: E402
from v41 import v40, v33, v34, EV, torch, KMeans               # noqa: E402

TASKS = ('100to50', '100to75', '50to100', '75to100', '50to75', '75to50')
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
_V33_LOAD = v33.load
NSUB = 300


def load_task(task, sp):
    if task == '100to50':
        return _V33_LOAD(sp)
    if task == '100to75':
        import run75
        return run75.load75(sp)
    import run_mt
    run_mt.CUR['task'] = task
    return run_mt.loadmt(sp)


def subset_target(d, keep):
    ma, me = np.isin(d['ya'], keep), np.isin(d['ye'], keep)
    Xa, Xe = d['Xa'][ma], d['Xe'][me]
    mu, sd = Xa.mean(0), Xa.std(0)
    sd[sd == 0] = 1
    out = dict(d, Xa=(Xa - mu) / sd, Xe=(Xe - mu) / sd, ya=d['ya'][ma], ye=d['ye'][me])
    out['unknown'] = [u for u in d['unknown'] if u in keep]
    return out


# ------------------------------------------------------------------ direction C
def c_test(Sa, la, vmap, sub, rho, known, seed):
    """Every unknown cluster q: d_q = min_c energy(sub_q, T_c), T_c = T_adapt windows of the clusters assigned to known
    class index c (<= 300 drawn with default_rng([seed, 2026]), classes in index order). d_q <= rho -> q assigned to the
    arg-min class. Single pass; pools fixed before the test."""
    rng = np.random.default_rng([seed, 2026])
    pools = []
    for c in range(len(known)):
        ix = np.where(np.isin(la, [q for q, v in vmap.items() if v == c]))[0]
        if len(ix) > NSUB:
            ix = rng.choice(ix, NSUB, replace=False)
        pools.append(Sa[ix])
    K = len(sub)
    new, log = dict(vmap), []
    for q in range(K):
        if q in vmap:
            continue
        dist = [v33.energy(sub[q], P) for P in pools]
        c = int(np.argmin(dist))
        log.append(dict(q=q, d=float(dist[c]), c=c, absorbed=bool(dist[c] <= rho)))
        if dist[c] <= rho:
            new[q] = c
    return new, log


def method_C_full(Ss, Sa, Se, d, seed):
    return decide(Ss, Sa, Se, d, seed, True)


def method_orig(Ss, Sa, Se, d, seed):
    """= v41.method_v1_full without its internal evaluate_g / evaluate_final equality assert (which compares NaN
    in the closed-set scenario). Same k-means, energies, match_OT(E, True), merging; checked equal in smoke_ac.py."""
    return decide(Ss, Sa, Se, d, seed, False)


def decide(Ss, Sa, Se, d, seed, use_c):
    K = v41.K
    known, unknown, ya = d['known'], d['unknown'], d['ya']
    rho, _ = v34.rho_source(Ss, d, seed)
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Sa)
    cent, la = km.cluster_centers_, km.labels_
    P = [Ss[d['lab'] & (d['ys'] == k)] for k in known]
    E, _ = v33.energy_matrix(Sa, la, K, P, seed)
    sub = v34.subsamples(Sa, la, K, seed)
    pe = v33.nearest(Se, cent)
    if use_c:
        ot0, _ = v34.match_OT(E, False)                # steps 1-3 only; step 4 replaced by the C test
        ot, clog = c_test(Sa, la, ot0, sub, rho, known, seed)
    else:
        ot0, _ = v34.match_OT(E, True)                 # frozen steps 1-4
        ot, clog = ot0, []
    g, _ = v34.merge_unknown([q for q in range(K) if q not in ot], sub, rho)
    final = np.array([known[ot[int(q)]] if int(q) in ot else 100 + g[int(q)] for q in pe], np.int64)
    pa = np.array([known[ot[int(q)]] if int(q) in ot else 100 + g[int(q)] for q in la], np.int64)
    n_unk = len(set(g.values()))
    diag = dict(rho_s=rho, c_log=clog, n_unknown_clusters_before_C=K - len(ot0), n_unknown_clusters=K - len(ot),
                vmap={str(q): v for q, v in ot.items()}, n_unknown_cat=n_unk)
    return dict(eval=metrics(final, d['ye'], known, unknown, n_unk), diag=diag), final, \
        dict(pa=pa, la=la, cent=cent, n_unk=n_unk, vmap=ot)


# ------------------------------------------------------------------ metrics
def metrics(final, ye, known, unknown, n_unk):
    final, ye = np.asarray(final), np.asarray(ye)
    isk = np.isin(ye, known)
    out = dict(false_reject=float((final[isk] >= 100).mean()), acc_known_closed=float((final[isk] == ye[isk]).mean()),
               says_no_unknown=bool(n_unk == 0), n_unknown_cat=int(n_unk), frac_pred_unknown=float((final >= 100).mean()))
    if (~isk).any():
        ev = EV.evaluate_final(final, ye, known, unknown, n_unk)
        out.update({m: ev[m] for m in EV.METRICS})
    return out


# ------------------------------------------------------------------ method v2 with a given decision function
def run_v2(d, seed, decide):
    """= v41.run_job, arm PL-cat (hard = False, rep = 'cat'), decision function `decide` in every round (0-3).
    Returns per-round eval, final T_eval labels, and the round-3 state (for direction A)."""
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    res0, final0, info0 = decide(*X3, d, seed)
    w0 = v41.confidence(X3[1], info0['cent'])
    sel0 = w0 >= np.median(w0)
    Xs_t, Xa_t = (torch.as_tensor(np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa']))
    torch.manual_seed(seed)
    enc, head = v40.MLP(d['Xs'].shape[1]), v40.proj_head()
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
    pa, w, sel, S3 = info0['pa'], w0, sel0, X3
    rounds = []
    for rnd in range(1, v41.ROUNDS + 1):
        nnl = v41.nearest_label(S3[0], S3[1], d, pa)
        v41.train_round(enc, head, opt, d, Xs_t, Xa_t, pa, w, sel, nnl, False)
        Z = [v40.embed(enc, np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa'], d['Xe'])]
        S3 = v40.concat(X3, v40.ztilde(*Z))
        res, final, info = decide(*S3, d, seed)
        rounds.append(res['eval'])
        w = v41.confidence(S3[1], info['cent'])
        sel = w >= np.median(w)
        pa = info['pa']
    return dict(v1=res0, v1_final=final0, v1_info=info0, rounds=rounds, final=final, info=info, res=res, S3=S3)
