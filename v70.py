"""v7.0 (design-v3/addendum_v7_0.md): decision-confidence weighted SupCon. Arms DC (w * c), DC-only (c), V2 (c = 1, check only).
Everything else = method v2 (v41r-cs/v41.py, read-only import)."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v41r-cs')
import v41                                                     # noqa: E402
from v41 import v40, v33, v34, EV, torch                       # noqa: E402

ARMS = ('DC', 'DC-only', 'V2')


def cluster_conf(res, info):
    e = np.asarray(res['diag']['e'], float)
    t, _, _ = v34.otsu_split(e)
    m = np.abs(np.log(np.maximum(e, v34.EPS)) - t)
    c = m / m.max() if m.max() > 0 else np.ones_like(m)
    return c[info['la']], float(t)


def anchor(arm, w, cw):
    return {'DC': w * cw, 'DC-only': cw, 'V2': w}[arm]


def run_job(sp, seed, arms):
    d = v33.load(sp)
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    out, preds = dict(split=sp, seed=seed), {}
    res0, final0, info0 = v41.method_v1_full(*X3, d, seed)
    w0 = v41.confidence(X3[1], info0['cent'])
    sel0 = w0 >= np.median(w0)
    cw0, _ = cluster_conf(res0, info0)
    out['round0'] = res0['eval']
    preds['r0_final'] = final0
    Xs_t, Xa_t = (torch.as_tensor(np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa']))
    for arm in arms:
        torch.manual_seed(seed)
        enc, head = v40.MLP(d['Xs'].shape[1]), v40.proj_head()
        opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
        pa, w, cw, sel, S3 = info0['pa'], w0, cw0, sel0, X3
        rounds = []
        for rnd in range(1, v41.ROUNDS + 1):
            nnl = v41.nearest_label(S3[0], S3[1], d, pa)
            v41.train_round(enc, head, opt, d, Xs_t, Xa_t, pa, anchor(arm, w, cw), sel, nnl, False)
            Z = [v40.embed(enc, np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa'], d['Xe'])]
            S3 = v40.concat(X3, v40.ztilde(*Z))
            res, final, info = v41.method_v1_full(*S3, d, seed)
            rounds.append(dict(eval=res['eval'], pl_all=v41.pl_metrics(info['pa'], d['ya'], d['known'], d['unknown']),
                               anchor_mean=float(np.mean(anchor(arm, w, cw)[sel]))))
            preds[f'{arm}_r{rnd}_final'] = final
            pa = info['pa']
            w = v41.confidence(S3[1], info['cent'])
            sel = w >= np.median(w)
            cw, _ = cluster_conf(res, info)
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
    return sp, seed, out['t']


if __name__ == '__main__':
    import multiprocessing as mp
    if sys.argv[1] == 'check':
        od = '/projects/sandbox/v70/check'
        todo = [(sp, 0, ('V2',), od) for sp in EV.SPL]
    else:
        od = '/projects/sandbox/v70/runs'
        todo = [(sp, s, ('DC', 'DC-only'), od) for sp in EV.SPL for s in range(10)]
    todo = [x for x in todo if not os.path.exists(f'{x[3]}/{x[0]}_s{x[1]}.json')]
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            print(*r, flush=True)
