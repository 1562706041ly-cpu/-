"""v8.0 (design-v3/addendum_v8_0.md): classifier head (CE), information maximisation (IM), cross-view pseudo-label check (CV).
Read-only imports of the frozen v41 / v40 / v33 / v34 code."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v41r-cs')
import v41                                                     # noqa: E402
from v41 import v40, v33, v34, EV, torch, F                    # noqa: E402

ARMS = {'V2': (False, False, False), 'CE': (True, False, False), 'CE-IM': (True, True, False), 'CE-IM-CV': (True, True, True)}


def align(p_ref, p_v):
    """map unknown categories of p_v to those of p_ref (Hungarian, max overlap on windows unknown in both)."""
    both = (p_ref >= 100) & (p_v >= 100)
    cv, cr = sorted(set(int(x) for x in p_v if x >= 100)), sorted(set(int(x) for x in p_ref if x >= 100))
    mp = v41.hung_map(p_v[both], p_ref[both], cv, cr)
    return np.array([mp.get(int(x), -999) if x >= 100 else int(x) for x in p_v])


def train_round(enc, head, opt, hopt, d, Xs_t, Xa_t, pa, w, sel, nnl, use_ce, use_im):
    src_idx = [torch.as_tensor(np.where(d['lab'] & (d['ys'] == c))[0]) for c in d['known']]
    ys_t = torch.as_tensor(np.asarray(d['ys'], np.int64))
    sel_idx = torch.as_tensor(np.where(sel)[0])
    pa_t = torch.as_tensor(pa)
    w_t = torch.as_tensor(w, dtype=torch.float32)
    labs = sorted(nnl)
    lmap = {l: i for i, l in enumerate(labs)}
    parts = []
    for _ in range(v41.STEPS):
        enc.train(); head.train()
        bs = torch.cat([ix[torch.randint(len(ix), (v41.N_SRC_PER_CLASS,))] for ix in src_idx])
        bt = sel_idx[torch.randperm(len(sel_idx))[:v41.N_TGT]]
        x = torch.cat([Xs_t[bs], Xa_t[bt]])
        y = torch.cat([ys_t[bs], pa_t[bt]])
        a = torch.cat([torch.ones(len(bs)), w_t[bt]])
        yi = torch.as_tensor([lmap[int(v)] for v in y])
        z = enc(x)
        loss = v41.supcon(head(z), yi, a, torch.ones(len(y), len(y)))
        rec = {}
        if use_ce:
            logits = opt.cls(z)
            ce = (F.cross_entropy(logits, yi, reduction='none') * a).sum() / a.sum()
            loss = loss + ce; rec['ce'] = float(ce)
            if use_im:
                p = F.softmax(logits[len(bs):], 1)
                cond = -(p * torch.log(p + 1e-8)).sum(1).mean()
                pm = p.mean(0)
                marg = -(pm * torch.log(pm + 1e-8)).sum()
                im = cond - marg
                loss = loss + im; rec['im'] = float(im)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('non-finite loss')
        opt.zero_grad()
        if hopt is not None:
            hopt.zero_grad()
        loss.backward()
        opt.step()
        if hopt is not None:
            hopt.step()
        parts.append(rec)
    return parts


def run_job(sp, seed, arms):
    d = v33.load(sp)
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    out, preds = dict(split=sp, seed=seed), {}
    res0, final0, info0 = v41.method_v1_full(*X3, d, seed)
    w0 = v41.confidence(X3[1], info0['cent'])
    sel0 = w0 >= np.median(w0)
    px = info0['pa']
    out['round0'] = res0['eval']
    Xs_t, Xa_t = (torch.as_tensor(np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa']))
    for arm in arms:
        use_ce, use_im, use_cv = ARMS[arm]
        torch.manual_seed(seed)
        enc, head = v40.MLP(d['Xs'].shape[1]), v40.proj_head()
        opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
        pa, w, sel, S3, pz = info0['pa'], w0, sel0, X3, None
        rounds = []
        for rnd in range(1, v41.ROUNDS + 1):
            nnl = v41.nearest_label(S3[0], S3[1], d, pa)
            keep = sel.copy()
            if use_cv:
                ok = align(pa, px) == pa
                if pz is not None:
                    ok &= align(pa, pz) == pa
                keep = sel & ok
            hopt = None
            if use_ce:
                st = torch.get_rng_state()
                opt.cls = torch.nn.Linear(64, len(nnl))
                torch.set_rng_state(st)
                hopt = torch.optim.Adam(opt.cls.parameters(), 1e-3, weight_decay=1e-4)
            parts = train_round(enc, head, opt, hopt, d, Xs_t, Xa_t, pa, w, keep, nnl, use_ce, use_im)
            Z = [v40.embed(enc, np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa'], d['Xe'])]
            Z3 = v40.ztilde(*Z)
            S3 = v40.concat(X3, Z3)
            if use_cv:
                _, _, infz = v41.method_v1_full(*Z3, d, seed)
                pz = infz['pa']
            plk = v41.pl_metrics(pa, d['ya'], d['known'], d['unknown'], keep)
            res, final, info = v41.method_v1_full(*S3, d, seed)
            rounds.append(dict(eval=res['eval'], pl_all=v41.pl_metrics(info['pa'], d['ya'], d['known'], d['unknown']),
                               train_pl=plk, kept_frac_of_sel=float(keep.sum() / max(sel.sum(), 1)),
                               parts_last={k: float(np.mean([p.get(k, 0) for p in parts[-50:]])) for k in (parts[-1] if parts else {})}))
            preds[f'{arm}_r{rnd}_final'] = final
            pa = info['pa']
            w = v41.confidence(S3[1], info['cent'])
            sel = w >= np.median(w)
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
        od = '/projects/sandbox/v80/check'
        todo = [(sp, 0, ('V2',), od) for sp in EV.SPL]
    else:
        od = '/projects/sandbox/v80/runs'
        todo = [(sp, s, ('CE', 'CE-IM', 'CE-IM-CV'), od) for sp in EV.SPL for s in range(10)]
    todo = [x for x in todo if not os.path.exists(f'{x[3]}/{x[0]}_s{x[1]}.json')]
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            print(*r, flush=True)
