"""ab-confirm (register_ab_confirm.md): run v1 / v2 (sandbox CPU, frozen code via ac-dev/common_ac.run_v2) on every
HUST unit (target 20 / 70 Hz x T0-T5) and seed 0-9, and write the GPU package ab_hust.npz in the layout of
ab-gpu/build (pool F, W, per-unit indices, labels, v2 final / pa / K_u for seeds 0-2).
Usage: python build_confirm.py UNSEAL | SMOKE   (SMOKE: target = source = 40 Hz, numbers meaningless)"""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
for p in ('/projects/sandbox/hust', '/projects/sandbox/ac-dev'):
    sys.path.insert(0, p)
import data_hust as DH                                         # noqa: E402


def one(a):
    tgt, sp, seed, mode = a
    import torch
    torch.set_num_threads(1)
    import data_hust as DH
    DH.UNSEALED['ok'] = mode == 'UNSEAL'
    import common_ac as C
    from common_ac import v41
    d = DH.load(sp, tgt)
    r = C.run_v2(d, seed, C.method_orig)
    K_u = v41.K - len(r['res']['diag']['vmap'])
    M = lambda f, n: C.metrics(f, d['ye'], d['known'], d['unknown'], n)
    return dict(target=tgt, split=sp, seed=seed, v1=M(r['v1_final'], r['v1_info']['n_unk']),
                v2=M(r['final'], r['info']['n_unk']), final=r['final'].tolist(), pa=r['info']['pa'].tolist(), K_u=int(K_u))


if __name__ == '__main__':
    import multiprocessing as mp
    mode = sys.argv[1]
    DH.UNSEALED['ok'] = mode == 'UNSEAL'
    tg = (20, 70) if mode == 'UNSEAL' else (40,)
    out = f'/projects/sandbox/hust/{"confirm" if mode == "UNSEAL" else "smoke"}'
    os.makedirs(out, exist_ok=True)
    todo = [(t, sp, s, mode) for t in tg for sp in DH.SPL for s in (range(10) if mode == 'UNSEAL' else (0,))]
    t0 = time.time()
    with mp.get_context('spawn').Pool(6) as p:
        R = p.map(one, todo)
    json.dump([{k: v for k, v in o.items() if k not in ('final', 'pa')} for o in R], open(f'{out}/v1v2.json', 'w'), default=float)
    # GPU package
    Fp, Wp, flat = [], [], {}
    key = {}
    for t in tg:
        for sp in DH.SPL:
            b = DH.build(sp, t); W = DH.windows(sp, t); d = DH.load(sp, t)
            si, ti, part = b['si'], b['ti'], b['part']
            idx = {}
            for nm, rows, Wk in (('s', si, W['s']), ('a', ti[part == 0], W['a']), ('e', ti[part == 1], W['e'])):
                r = []
                for k, w in zip(rows, Wk):
                    kk = (int(b['meta']['speed_hz'][k]), str(b['meta']['record'][k]), int(b['meta']['win'][k]))
                    if kk not in key:
                        key[kk] = len(Fp); Fp.append(b['X'][k]); Wp.append(w)
                    r.append(key[kk])
                idx[nm] = np.array(r)
            P = np.array(Fp)
            for nm, ref in (('s', d['Xs']), ('a', d['Xa']), ('e', d['Xe'])):
                X = P[idx[nm]]
                base = P[idx['s']] if nm == 's' else P[idx['a']]
                mu, sd = base.mean(0), base.std(0); sd[sd == 0] = 1
                assert np.array_equal((X - mu) / sd, ref), (t, sp, nm)
            u = f'h40to{t}_{sp}'
            for k, v in dict(s=idx['s'], a=idx['a'], e=idx['e'], ys=d['ys'], lab=d['lab'], ya=d['ya'], ye=d['ye']).items():
                flat[f'{u}|{k}'] = v
            for o in R:
                if o['target'] == t and o['split'] == sp and o['seed'] <= 2:
                    s = o['seed']
                    flat[f'{u}|final_v2_s{s}'] = np.array(o['final'], np.int64)
                    flat[f'{u}|pa_v2_s{s}'] = np.array(o['pa'], np.int64)
                    flat[f'{u}|K_u_s{s}'] = np.int64(o['K_u'])
            if mode == 'SMOKE':
                for s in (1, 2):
                    for k in ('final_v2', 'pa_v2', 'K_u'):
                        flat[f'{u}|{k}_s{s}'] = flat[f'{u}|{k}_s0']
    units = sorted(set(k.split('|')[0] for k in flat))
    np.savez_compressed(f'{out}/ab_hust.npz', F=np.array(Fp), W=np.array(Wp), units=np.array(units), **flat)
    print(len(R), 'v1/v2 runs,', len(units), 'units, pool', np.array(Fp).shape, round(time.time() - t0), 's')
