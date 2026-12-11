"""v50-cs: design v5.0 (design-v3/addendum_v5_0.md, sha256 1093d586...): cluster-level energy-distance alignment loss.
One job = (split, seed). Arms: ALN (SupCon + pull + push + sep), ALN-noSep (SupCon + pull + push), ALN-pull (SupCon + pull).
Everything else = method v2 (PL-cat of v41r-cs/v41.py, read-only import): round 0 teacher = method v1 on x~, 3 rounds x
1000 steps, w >= median selection, r = L2([L2(x~), L2(z~)]), decision = method v1 pipeline on r.

Arm 'PL-cat' (no alignment terms) is only used for the reproduction check (seed 0 must equal v41-cs/runs exactly).
Alignment sampling uses its own numpy rng (default_rng(seed + 50000 + round)); the torch stream of the SupCon batch is the
same code path as v41. T_adapt labels are never used in training or decisions.
"""
import json
import os
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v41r-cs')
import v41                                                     # noqa: E402  (read-only)
from v41 import v40, v33, v34, EV, torch, F                    # noqa: E402

OUT = '/projects/sandbox/v50-cs'
N_ALN = 16
ARMS = {'ALN': ('pull', 'push', 'sep'), 'ALN-noSep': ('pull', 'push'), 'ALN-pull': ('pull',), 'PL-cat': ()}


def energy_t(P, Q):
    """V-statistic energy distance with chord (Euclidean) distance, differentiable (sqrt clamped at 1e-12)."""
    d = lambda A, B: torch.sqrt(torch.clamp(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1), min=1e-12))
    return 2 * d(P, Q).mean() - d(P, P).mean() - d(Q, Q).mean()


@torch.no_grad()
def embed_h(enc, head, X, bs=256):
    enc.eval(); head.eval()
    out = torch.cat([F.normalize(head(enc(torch.as_tensor(X[i:i + bs]))), dim=1) for i in range(0, len(X), bs)])
    return out.double().numpy()


def round_structure(info, sel, d, enc, head, Xs, seed):
    """Known clusters (cluster id -> known class) and unknown groups (group id -> T_adapt rows), selected rows only;
    margins m_k, m_u on the projection space h at the start of the round."""
    pa, la = info['pa'], info['la']
    known = d['known']
    kc, ug = {}, {}
    for q in np.unique(la):
        rows = np.where((la == q) & sel)[0]
        cat = int(pa[la == q][0])
        if len(rows) == 0:
            continue
        if cat < 100:
            kc[int(q)] = (known.index(cat), rows)
        else:
            ug.setdefault(cat, []).append(rows)
    ug = {g: np.concatenate(v) for g, v in ug.items()}
    Hs = embed_h(enc, head, Xs)
    P = [Hs[d['lab'] & (d['ys'] == c)] for c in known]
    m_k = min(v33.energy(P[a], P[b]) for a in range(len(P)) for b in range(len(P)) if a != b)
    m_u, _ = v34.rho_source(Hs, d, seed)
    return kc, ug, float(m_k), float(m_u)


def train_round(enc, head, opt, d, Xs_t, Xa_t, pa, w, sel, nnl, terms, struct, rng):
    """v41.train_round (hard = False) + alignment terms on h of the same source batch and extra target windows."""
    src_idx = [torch.as_tensor(np.where(d['lab'] & (d['ys'] == c))[0]) for c in d['known']]
    ys_t = torch.as_tensor(np.asarray(d['ys'], np.int64))
    sel_idx = torch.as_tensor(np.where(sel)[0])
    pa_t = torch.as_tensor(pa)
    w_t = torch.as_tensor(w, dtype=torch.float32)
    labs = sorted(nnl)
    lmap = {l: i for i, l in enumerate(labs)}
    kc, ug, m_k, m_u = struct
    curve, parts_log = [], []
    nk = len(d['known'])
    for _ in range(v41.STEPS):
        enc.train(); head.train()
        bs = torch.cat([ix[torch.randint(len(ix), (v41.N_SRC_PER_CLASS,))] for ix in src_idx])
        bt = sel_idx[torch.randperm(len(sel_idx))[:v41.N_TGT]]
        x = torch.cat([Xs_t[bs], Xa_t[bt]])
        y = torch.cat([ys_t[bs], pa_t[bt]])
        a = torch.cat([torch.ones(len(bs)), w_t[bt]])
        yi = torch.as_tensor([lmap[int(v)] for v in y])
        beta = torch.ones(len(y), len(y))
        hh = head(enc(x))
        loss = v41.supcon(hh, yi, a, beta)
        parts = {}
        if terms:
            hs = F.normalize(hh[:len(bs)], dim=1)
            Hc = [hs[k * v41.N_SRC_PER_CLASS:(k + 1) * v41.N_SRC_PER_CLASS] for k in range(nk)]
            keys = [('k', q) for q in kc] + ([('u', g) for g in ug] if ('push' in terms or 'sep' in terms) else [])
            if keys:
                idx = [rng.choice(kc[k][1] if t == 'k' else ug[k], N_ALN, replace=True) for t, k in keys]
                ht = F.normalize(head(enc(Xa_t[torch.as_tensor(np.concatenate(idx))])), dim=1)
                blk = {key: ht[i * N_ALN:(i + 1) * N_ALN] for i, key in enumerate(keys)}
                if 'pull' in terms and kc:
                    parts['pull'] = torch.stack([energy_t(blk[('k', q)], Hc[kc[q][0]]) for q in kc]).mean()
                gs = [g for g in ug]
                if 'push' in terms and gs:
                    parts['push'] = torch.stack([torch.clamp(m_k - energy_t(blk[('u', g)], Hc[c]), min=0)
                                                 for g in gs for c in range(nk)]).mean()
                if 'sep' in terms and len(gs) > 1:
                    parts['sep'] = torch.stack([torch.clamp(m_u - energy_t(blk[('u', g)], blk[('u', g2)]), min=0)
                                                for i, g in enumerate(gs) for g2 in gs[i + 1:]]).mean()
            for v in parts.values():
                loss = loss + v
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('non-finite loss')
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(float(loss.detach()))
        parts_log.append({k: float(v.detach()) for k, v in parts.items()})
    return curve, parts_log


def run_job(sp, seed, arms):
    d = v33.load(sp)
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    out, preds, t = dict(split=sp, seed=seed), {}, {}
    res0, final0, info0 = v41.method_v1_full(*X3, d, seed)
    w0 = v41.confidence(X3[1], info0['cent'])
    sel0 = w0 >= np.median(w0)
    out['round0'] = dict(eval=res0['eval'])
    preds['r0_final'] = final0
    Xs_t, Xa_t = (torch.as_tensor(np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa']))
    for arm in arms:
        terms = ARMS[arm]
        torch.manual_seed(seed)
        enc, head = v40.MLP(d['Xs'].shape[1]), v40.proj_head()
        opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
        pa, w, sel, S3, info = info0['pa'], w0, sel0, X3, info0
        rounds = []
        for rnd in range(1, v41.ROUNDS + 1):
            nnl = v41.nearest_label(S3[0], S3[1], d, pa)
            struct = round_structure(info, sel, d, enc, head, np.asarray(d['Xs'], np.float32), seed) if terms else ({}, {}, 0, 0)
            rng = np.random.default_rng(seed + 50000 + rnd)
            t0 = time.time()
            curve, plog = train_round(enc, head, opt, d, Xs_t, Xa_t, pa, w, sel, nnl, terms, struct, rng)
            t[f'{arm}_r{rnd}'] = time.time() - t0
            Z = [v40.embed(enc, np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa'], d['Xe'])]
            S3 = v40.concat(X3, v40.ztilde(*Z))
            res, final, info = v41.method_v1_full(*S3, d, seed)
            w = v41.confidence(S3[1], info['cent'])
            sel = w >= np.median(w)
            rec = dict(eval=res['eval'], n_unknown_cat=res['diag']['n_unknown_cat'],
                       pl_all=v41.pl_metrics(info['pa'], d['ya'], d['known'], d['unknown']),
                       struct=dict(n_known_clusters=len(struct[0]), n_unknown_groups=len(struct[1]), m_k=struct[2], m_u=struct[3]),
                       loss_first=curve[:5], loss_last=float(np.mean(curve[-50:])),
                       parts_first=plog[0] if plog else {}, parts_last={k: float(np.mean([p.get(k, 0) for p in plog[-50:]]))
                                                                     for k in (plog[-1] if plog else {})})
            rounds.append(rec)
            preds[f'{arm}_r{rnd}_final'] = final
            pa = info['pa']
        out[arm] = dict(rounds=rounds, final_eval=rounds[-1]['eval'])
    out['t'] = t
    return out, preds


def job(args):
    sp, seed, arms, od = args
    torch.set_num_threads(1)
    t0 = time.time()
    out, preds = run_job(sp, seed, arms)
    out['t_total'] = time.time() - t0
    os.makedirs(f'{od}/runs', exist_ok=True)
    np.savez_compressed(f'{od}/runs/{sp}_s{seed}_preds.npz', **preds)
    json.dump(out, open(f'{od}/runs/{sp}_s{seed}.json', 'w'), default=float)
    return sp, seed, out['t_total']


if __name__ == '__main__':
    import multiprocessing as mp
    mode = sys.argv[1]
    if mode == 'check':                       # reproduction: PL-cat, seed 0, 6 splits -> runs_check
        OUT = OUT + '/check'
        todo = [(sp, 0, ('PL-cat',), OUT) for sp in EV.SPL]
    else:
        todo = [(sp, s, ('ALN', 'ALN-noSep', 'ALN-pull'), OUT) for sp in EV.SPL for s in range(10)]
        a, b = (int(v) for v in sys.argv[2].split(':'))
        todo = todo[a:b]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/runs/{x[0]}_s{x[1]}.json')]
    with mp.get_context('spawn').Pool(6) as pool:
        for sp, s, tt in pool.imap_unordered(job, todo):
            print(sp, s, f'{tt:.0f}s', flush=True)
