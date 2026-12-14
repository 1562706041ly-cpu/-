"""v10.0 (design-v3/addendum_v10_0.md): decision-guided open-set contrastive loss, 6 variants.
Read-only imports: v41 (method v2), v91.sr (suspicious set)."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v41r-cs')
sys.path.insert(0, '/projects/sandbox/v91')
import v41                                                     # noqa: E402
import v91                                                     # noqa: E402
from v41 import v40, v33, v34, EV, torch, F                    # noqa: E402

ARMS = {'S-A1': ('A1', None), 'S-A2': ('A2', None), 'O-A1-M1': ('A1', 'M1'), 'O-A1-M2': ('A1', 'M2'),
        'O-A2-M1': ('A2', 'M1'), 'O-A2-M2': ('A2', 'M2'), 'V2': (None, None)}
N_SUS, TAU = 32, 0.1


def train_round(enc, head, opt, d, Xs_t, Xa_t, pa, w, sel, nnl, sus, mode, marg, rng):
    src_idx = [torch.as_tensor(np.where(d['lab'] & (d['ys'] == c))[0]) for c in d['known']]
    ys_t = torch.as_tensor(np.asarray(d['ys'], np.int64))
    sel_idx = torch.as_tensor(np.where(sel)[0])
    pa_t = torch.as_tensor(pa)
    w_t = torch.as_tensor(w, dtype=torch.float32)
    sus_t = torch.as_tensor(sus)
    sus_idx = np.where(sus)[0]
    labs = sorted(nnl)
    lmap = {l: i for i, l in enumerate(labs)}
    nk = len(d['known'])
    logs = []
    for _ in range(v41.STEPS):
        enc.train(); head.train()
        bs = torch.cat([ix[torch.randint(len(ix), (v41.N_SRC_PER_CLASS,))] for ix in src_idx])
        bt = sel_idx[torch.randperm(len(sel_idx))[:v41.N_TGT]]
        extra = torch.as_tensor(rng.choice(sus_idx, N_SUS, replace=True)) if (mode and len(sus_idx)) else torch.zeros(0, dtype=torch.long)
        bt_all = torch.cat([bt, extra])
        x = torch.cat([Xs_t[bs], Xa_t[bt_all]])
        y = torch.cat([ys_t[bs], pa_t[bt_all]])
        a = torch.cat([torch.ones(len(bs)), w_t[bt_all]])
        yi = torch.as_tensor([lmap[int(v)] for v in y])
        is_s = torch.cat([torch.zeros(len(bs), dtype=torch.bool), sus_t[bt_all]])
        if mode == 'A1':
            yi = torch.where(is_s, len(labs) + torch.arange(len(yi)), yi)
        elif mode == 'A2':
            yi = torch.where(is_s, torch.full_like(yi, len(labs)), yi)
        hr = head(enc(x))
        h = F.normalize(hr, dim=1)
        loss = v41.supcon(hr, yi, a, torch.ones(len(y), len(y)))
        rec = {}
        if marg and is_s.any():
            mu = torch.stack([F.normalize(h[k * v41.N_SRC_PER_CLASS:(k + 1) * v41.N_SRC_PER_CLASS].mean(0), dim=0) for k in range(nk)]).detach()
            if marg == 'M1':
                S = mu @ mu.t()
                m = S[~torch.eye(nk, dtype=torch.bool)].max().detach()
            else:
                m = torch.zeros(())
            lo = F.softplus((h[is_s] @ mu.t() - m) / TAU).max(1).values.mean()
            loss = loss + lo
            rec = dict(l_open=float(lo), m=float(m))
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('non-finite')
        opt.zero_grad(); loss.backward(); opt.step()
        logs.append(rec)
    return logs


def run_job(sp, seed, arms):
    d = v33.load(sp)
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    isk = np.isin(d['ya'], d['known'])
    out, preds = dict(split=sp, seed=seed), {}
    res0, final0, info0 = v41.method_v1_full(*X3, d, seed)
    w0 = v41.confidence(X3[1], info0['cent'])
    out['round0'] = res0['eval']
    Xs_t, Xa_t = (torch.as_tensor(np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa']))
    for arm in arms:
        mode, marg = ARMS[arm]
        torch.manual_seed(seed)
        enc, head = v40.MLP(d['Xs'].shape[1]), v40.proj_head()
        opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
        res, info, w, S3 = res0, info0, w0, X3
        rounds = []
        for rnd in range(1, v41.ROUNDS + 1):
            pa = info['pa']
            sel = w >= np.median(w)
            sus = v91.sr(S3, d, res, info, seed)[3] if mode else np.zeros(len(pa), bool)
            wrong = np.where(isk, pa != d['ya'], pa < 100)
            nnl = v41.nearest_label(S3[0], S3[1], d, pa)
            logs = train_round(enc, head, opt, d, Xs_t, Xa_t, pa, w, sel, nnl, sus, mode, marg,
                               np.random.default_rng(seed + 70000 + rnd))
            Z = [v40.embed(enc, np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa'], d['Xe'])]
            S3 = v40.concat(X3, v40.ztilde(*Z))
            res, final, info = v41.method_v1_full(*S3, d, seed)
            lo = [l for l in logs if l]
            rounds.append(dict(eval=res['eval'], sus_frac=float(sus.mean()),
                               sus_wrong=float(wrong[sus].mean()) if sus.any() else float('nan'),
                               l_open_first=lo[0]['l_open'] if lo else None, l_open_last=float(np.mean([l['l_open'] for l in lo[-50:]])) if lo else None,
                               m=float(np.mean([l['m'] for l in lo])) if lo else None))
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
        od = '/projects/sandbox/v100/check'; todo = [(sp, 0, ('V2',), od) for sp in EV.SPL]
    else:
        od = '/projects/sandbox/v100/runs'
        todo = [(sp, s, tuple(k for k in ARMS if k != 'V2'), od) for sp in EV.SPL for s in range(10)]
        if len(sys.argv) > 2:
            a, b = (int(v) for v in sys.argv[2].split(':')); todo = todo[a:b]
    todo = [x for x in todo if not os.path.exists(f'{x[3]}/{x[0]}_s{x[1]}.json')]
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            print(*r, flush=True)
