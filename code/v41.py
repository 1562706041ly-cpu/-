"""v41-cs: design v4.1 (design-v3/addendum_v4_1.md, sha256 61a86a4d...). One job = (split, seed), all 3 arms.

Arms: PL-cat (beta = 1, r = L2([x~, z~])), PL-HN-cat (hard negatives beta = 2, r = L2([x~, z~])), PL-z (beta = 1, r = z~).
Round 0 (teacher) = method v1 on x~ (shared by the 3 arms); rounds 1-3: 1000 SupCon steps each, then method v1's
decision pipeline on r gives the next pseudo-labels. Round-3 decision = final result.

Read-only reuse (nothing written there; no bytecode):
  v40-cs/v40.py   MLP, proj_head, embed, ztilde (per-domain standardisation + de-shift + L2), concat, method_v1 (body copied
                  below as method_v1_full, which additionally returns the per-window T_adapt decisions; equality with
                  v40.method_v1 is asserted at round 0), load (v33.load) and through it v33 / v34 / evaluate_cmp.
T_adapt true labels (d['ya']) are used only in diagnostics (pl_metrics, method v1 diag); never in training/decisions.
See decisions_prerun.md.
"""
import json
import os
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v40-cs')
import v40                                                    # noqa: E402
from v40 import v33, v34, EV, torch, F, KMeans, roc_auc_score  # noqa: E402
from scipy.optimize import linear_sum_assignment              # noqa: E402
from scipy.spatial.distance import cdist                      # noqa: E402

OUT = '/projects/sandbox/v41r-cs'
SPL = EV.SPL
SEEDS = (0, 1, 2)
K = 10
ROUNDS = 3
STEPS = 1000
N_SRC_PER_CLASS = 32
N_TGT = 128
TAU = 0.1
ARMS = {'PL-cat': (False, 'cat'), 'PL-HN-cat': (True, 'cat'), 'PL-z': (False, 'z')}


# ------------------------------------------------------------------ method v1 decision (= v40.method_v1 + per-window T_adapt output)
def method_v1_full(Ss, Sa, Se, d, seed):
    known, unknown, ya = d['known'], d['unknown'], d['ya']
    rho, rho_detail = v34.rho_source(Ss, d, seed)
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Sa)
    cent, la = km.cluster_centers_, km.labels_
    P = [Ss[d['lab'] & (d['ys'] == k)] for k in known]
    E, _ = v33.energy_matrix(Sa, la, K, P, seed)
    sub = v34.subsamples(Sa, la, K, seed)
    pe = v33.nearest(Se, cent)
    ot, otinfo = v34.match_OT(E, True)
    g, D = v34.merge_unknown([q for q in range(K) if q not in ot], sub, rho)
    ev = v34.evaluate_g(pe, d['ye'], ot, g, known, unknown)
    final = np.array([known[ot[int(q)]] if int(q) in ot else 100 + g[int(q)] for q in pe], np.int64)
    n_unk = len(set(g.values()))
    evc = EV.evaluate_final(final, d['ye'], known, unknown, n_unk)
    assert all(evc[m] == ev[m] for m in EV.METRICS), (evc, ev)
    # per-window T_adapt decisions (the pseudo-labels): same cluster -> category rule as for T_eval
    pa = np.array([known[ot[int(q)]] if int(q) in ot else 100 + g[int(q)] for q in la], np.int64)
    # diagnostics (T_adapt labels; not used by any decision) -- identical to v40.method_v1
    cnt = np.array(v33.comp(la, ya, K))
    purity = float(cnt.max(1).sum() / len(ya))
    e = E.min(1)
    is_unk = np.array([int(cnt[q].argmax()) not in known for q in range(K)])
    auroc = float(roc_auc_score(is_unk, e)) if 0 < is_unk.sum() < K else float('nan')
    diag = dict(purity=purity, auroc_e=auroc, n_unknown_major_clusters=int(is_unk.sum()),
                cdec=v34.cluster_decision_acc(cnt.tolist(), ot, known), rho_s=rho, e=e.tolist(),
                composition=cnt.tolist(), vmap={str(q): v for q, v in ot.items()},
                group={str(q): v for q, v in g.items()}, n_unknown_cat=n_unk)
    return dict(eval={m: ev[m] for m in ev}, diag=diag), final, dict(pa=pa, la=la, cent=cent, n_unk=n_unk)


# ------------------------------------------------------------------ section 4 ingredients
def confidence(Sa, cent):
    """w_i = 1 - d1/d2, Euclidean (chord) distances from T_adapt windows to the K = 10 k-means centres."""
    D = np.sort(cdist(Sa, cent), 1)
    return 1.0 - D[:, 0] / np.maximum(D[:, 1], 1e-12)


def nearest_label(Ss, Sa, d, pa):
    """For every label in the label space: the nearest other label by Euclidean distance between class centres
    (centre = mean of all windows carrying the label: labelled source windows of class c + T_adapt windows with
    pseudo-label c; unknown category u: T_adapt windows with pseudo-label u). Ties -> smallest label id."""
    labs = sorted(set(d['known']) | set(int(v) for v in pa))
    C = []
    for l in labs:
        parts = [Sa[pa == l]]
        if l in d['known']:
            parts.append(Ss[d['lab'] & (d['ys'] == l)])
        C.append(np.concatenate(parts).mean(0))
    D = cdist(np.array(C), np.array(C))
    np.fill_diagonal(D, np.inf)
    return {l: labs[int(np.argmin(D[i]))] for i, l in enumerate(labs)}


def supcon(h, y, a, beta):
    """h (n, 32) projection outputs; y (n,) int labels; a (n,) anchor weights; beta (n, n) negative weights.
    L = sum_i a_i [-1/|P(i)| sum_p log(exp(s_ip/t) / sum_{k!=i} beta_ik exp(s_ik/t))] / sum_i a_i over anchors with
    |P(i)| > 0."""
    z = F.normalize(h, dim=1)
    s = z @ z.t() / TAU
    n = len(y)
    eye = torch.eye(n, dtype=torch.bool)
    pos = (y[:, None] == y[None, :]) & ~eye
    lg = (s + torch.log(beta)).masked_fill(eye, float('-inf'))
    denom = torch.logsumexp(lg, 1, keepdim=True)
    logp = s - denom
    npos = pos.sum(1)
    valid = npos > 0
    mpos = (logp * pos).sum(1)[valid] / npos[valid]
    av = a[valid]
    return -(av * mpos).sum() / av.sum()


def train_round(enc, head, opt, d, Xs_t, Xa_t, pa, w, sel, nnl, hard):
    """1000 SupCon steps. Batch = 32 labelled source windows per known class (with replacement) + 128 selected
    T_adapt windows (uniform, without replacement within the batch). Source unlabelled windows not used."""
    src_idx = [torch.as_tensor(np.where(d['lab'] & (d['ys'] == c))[0]) for c in d['known']]
    ys_t = torch.as_tensor(np.asarray(d['ys'], np.int64))
    sel_idx = torch.as_tensor(np.where(sel)[0])
    pa_t = torch.as_tensor(pa)
    w_t = torch.as_tensor(w, dtype=torch.float32)
    labs = sorted(nnl)
    lmap = {l: i for i, l in enumerate(labs)}
    nn_of = torch.as_tensor([lmap[nnl[l]] for l in labs])
    curve = []
    for _ in range(STEPS):
        enc.train(); head.train()
        bs = torch.cat([ix[torch.randint(len(ix), (N_SRC_PER_CLASS,))] for ix in src_idx])
        bt = sel_idx[torch.randperm(len(sel_idx))[:N_TGT]]
        x = torch.cat([Xs_t[bs], Xa_t[bt]])
        y = torch.cat([ys_t[bs], pa_t[bt]])
        a = torch.cat([torch.ones(len(bs)), w_t[bt]])
        yi = torch.as_tensor([lmap[int(v)] for v in y])
        if hard:
            beta = 1.0 + (yi[None, :] == nn_of[yi][:, None]).float()   # k's label = nearest other label of i's label
        else:
            beta = torch.ones(len(y), len(y))
        loss = supcon(head(enc(x)), yi, a, beta)
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(float(loss.detach()))
    return curve


# ------------------------------------------------------------------ diagnostics (T_adapt labels)
def _open(p):
    return np.where(p >= 100, -1, p)


def hung_map(pu, yu, cats, classes):
    """Hungarian map unknown category -> class maximising overlap (rectangular; unmatched categories -> None)."""
    if not len(cats) or not len(classes):
        return {}
    M = np.array([[np.sum((pu == c) & (yu == u)) for u in classes] for c in cats])
    r, ci = linear_sum_assignment(-M)
    return {int(cats[i]): int(classes[j]) for i, j in zip(r, ci)}


def pl_metrics(pa, ya, known, unknown, mask=None):
    """Pseudo-label accuracy vs T_adapt truth. acc_open: known windows correct iff pa == class, unknown windows
    correct iff pa is an unknown category. acc_hung: unknown windows correct iff their category is Hungarian-matched
    (on all T_adapt unknown windows) to their true class. mask: subset for evaluation (matching from all windows)."""
    isk = np.isin(ya, known)
    cats = sorted(set(int(v) for v in pa if v >= 100))
    hm = hung_map(pa[~isk], ya[~isk], cats, unknown)
    ok_k = pa == ya
    ok_open = np.where(isk, ok_k, pa >= 100)
    ok_h = np.where(isk, ok_k, np.array([hm.get(int(p), -999) == y for p, y in zip(pa, ya)]))
    m = np.ones(len(pa), bool) if mask is None else mask
    out = dict(n=int(m.sum()), acc_open=float(ok_open[m].mean()), acc_hung=float(ok_h[m].mean()),
               acc_known=float(ok_k[m & isk].mean()) if (m & isk).any() else float('nan'),
               rec_unknown=float((pa[m & ~isk] >= 100).mean()) if (m & ~isk).any() else float('nan'),
               frac_true_unknown=float((~isk[m]).mean()))
    return out


def agreement(p, q):
    """open: same known class or both unknown. matched: exact after Hungarian renaming of q's unknown categories
    to p's (maximising overlap on windows unknown in both)."""
    op = float((_open(p) == _open(q)).mean())
    both = (p >= 100) & (q >= 100)
    cp, cq = sorted(set(int(v) for v in p if v >= 100)), sorted(set(int(v) for v in q if v >= 100))
    mp = hung_map(q[both], p[both], cq, cp)        # q-category -> p-category
    qq = np.array([mp.get(int(v), -999) if v >= 100 else v for v in q])
    return dict(open=op, matched=float((qq == p).mean()))


# ------------------------------------------------------------------ one job
def decision_record(res, final, info, d, prev_pa=None, w=None, sel=None):
    pa = info['pa']
    rec = dict(eval=res['eval'], diag=res['diag'],
               pl_all=pl_metrics(pa, d['ya'], d['known'], d['unknown']),
               pl_sel=pl_metrics(pa, d['ya'], d['known'], d['unknown'], sel),
               n_sel=int(sel.sum()), w_median=float(np.median(w)), w_mean=float(w.mean()),
               n_pseudo={str(k): int(v) for k, v in zip(*np.unique(pa, return_counts=True))})
    if prev_pa is not None:
        rec['agree_prev'] = agreement(pa, prev_pa)
    return rec


def run_job(sp, seed, d=None, steps=None):
    global STEPS
    if steps is not None:
        STEPS = steps
    if d is None:
        d = v33.load(sp)
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    out, preds, t = dict(split=sp, seed=seed), {}, {}

    # ---- round 0: teacher = method v1 on x~ (shared by the 3 arms)
    t0 = time.time()
    res0, final0, info0 = method_v1_full(*X3, d, seed)
    t['round0_decision'] = time.time() - t0
    ref, refinal = v40.method_v1(*X3, d, seed)
    chk = dict(eq_v40_eval=all(ref['eval'][k] == res0['eval'][k] for k in ref['eval']),
               eq_v40_final=bool(np.array_equal(refinal, final0)),
               eq_v40_purity_e=ref['diag']['purity'] == res0['diag']['purity'] and ref['diag']['e'] == res0['diag']['e'])
    assert all(chk.values()), chk
    w0 = confidence(X3[1], info0['cent'])
    sel0 = w0 >= np.median(w0)
    r0 = decision_record(res0, final0, info0, d, None, w0, sel0)
    out['round0'] = r0
    out['round0_check'] = chk
    preds['r0_pa'], preds['r0_w'], preds['r0_final'] = info0['pa'], w0, final0

    Xs_t, Xa_t = (torch.as_tensor(np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa']))
    for arm, (hard, rep) in ARMS.items():
        torch.manual_seed(seed)
        enc, head = v40.MLP(d['Xs'].shape[1]), v40.proj_head()
        opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
        pa, w, sel, S3 = info0['pa'], w0, sel0, X3
        rounds, curves = [], []
        for rnd in range(1, ROUNDS + 1):
            nnl = nearest_label(S3[0], S3[1], d, pa)
            t0 = time.time()
            curve = train_round(enc, head, opt, d, Xs_t, Xa_t, pa, w, sel, nnl, hard)
            t[f'{arm}_train_r{rnd}'] = time.time() - t0
            t0 = time.time()
            Z = [v40.embed(enc, np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa'], d['Xe'])]
            Z3 = v40.ztilde(*Z)
            S3 = v40.concat(X3, Z3) if rep == 'cat' else Z3
            res, final, info = method_v1_full(*S3, d, seed)
            w_new = confidence(S3[1], info['cent'])
            sel_new = w_new >= np.median(w_new)
            rec = decision_record(res, final, info, d, pa, w_new, sel_new)
            rec['nearest_label_used'] = {str(k): v for k, v in nnl.items()}
            rec['agree_v1_teval'] = agreement(final, final0)
            t[f'{arm}_decision_r{rnd}'] = time.time() - t0
            rounds.append(rec)
            curves.append(curve)
            preds[f'{arm}_r{rnd}_pa'], preds[f'{arm}_r{rnd}_w'], preds[f'{arm}_r{rnd}_final'] = info['pa'], w_new, final
            pa, w, sel = info['pa'], w_new, sel_new
        preds[f'{arm}_zs'], preds[f'{arm}_za'], preds[f'{arm}_ze'] = (z.astype(np.float32) for z in Z)
        out[arm] = dict(rounds=rounds, loss=curves, final_eval=rounds[-1]['eval'])
    out['t'] = t
    return out, preds


def job(args):
    sp, seed, nthr = args
    torch.set_num_threads(nthr)
    t0 = time.time()
    out, preds = run_job(sp, seed)
    out.update(t_total=time.time() - t0, torch_threads=nthr)
    os.makedirs(f'{OUT}/runs', exist_ok=True)
    np.savez_compressed(f'{OUT}/runs/{sp}_s{seed}_preds.npz', **preds)
    json.dump(out, open(f'{OUT}/runs/{sp}_s{seed}.json', 'w'))       # written last: marks the job finished
    return sp, seed, out['t_total'], {k: v for k, v in out['t'].items() if 'train' in k}


if __name__ == '__main__':
    import multiprocessing as mp
    nproc, nthr = int(sys.argv[1]), int(sys.argv[2])
    if len(sys.argv) > 4:                       # v41r: seed values "3,4,5,..." (only extension of v41-cs/v41.py)
        SEEDS = tuple(int(v) for v in sys.argv[4].split(','))
    todo = [(sp, s, nthr) for sp in SPL for s in SEEDS]
    if len(sys.argv) > 3:                       # job slice "a:b" (foreground execution within one shell call)
        a, b = (int(v) for v in sys.argv[3].split(':'))
        todo = todo[a:b]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/runs/{x[0]}_s{x[1]}.json')]   # skip finished
    t0 = time.time()
    print('start UTC', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'procs', nproc, 'threads', nthr,
          'jobs', [f'{x[0]}_s{x[1]}' for x in todo], flush=True)
    with mp.get_context('spawn').Pool(nproc) as pool:
        for sp, s, tt, tr in pool.imap_unordered(job, todo):
            print(f'{sp} seed {s} done in {tt:.0f}s train {sum(tr.values()):.0f}s (wall {time.time() - t0:.0f}s)', flush=True)
    print('end UTC', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'wall', round(time.time() - t0), 's', flush=True)
