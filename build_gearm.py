"""r1: GPU package for the gearbox M level (dev data, already unsealed). v2 (frozen run_v2) seeds 0-2 per unit,
pool of logged hand features + raw float16 windows (6 x 2048, decimated by extract_mcc5_m.py). Check: v2 final equals
mcc5/runs_a2gear (same CPU code); standardised pool rows equal data_m.load bit for bit."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
for p in ('/projects/sandbox/mcc5', '/projects/sandbox/motor', '/projects/sandbox/ac-dev'):
    sys.path.insert(0, p)


def one(a):
    t, sp, seed = a
    import torch; torch.set_num_threads(1)
    import data_m as DM; DM.UNSEALED['ok'] = True
    import common_ac as C
    from common_ac import v41
    d = DM.load(sp, t)
    r = C.run_v2(d, seed, C.method_orig)
    ref = np.load(f'/projects/sandbox/mcc5/runs_a2gear/{t}_{sp}_s{seed}.npz')
    assert np.array_equal(ref['v2'], r['final']), a
    return t, sp, seed, r['final'], r['info']['pa'], v41.K - len(r['res']['diag']['vmap'])


if __name__ == '__main__':
    import multiprocessing as mp
    import data_m as DM; DM.UNSEALED['ok'] = True
    t0 = time.time()
    todo = [(t, sp, s) for t in (1000, 2000) for sp in DM.SPL for s in (0, 1, 2)]
    with mp.get_context('spawn').Pool(6) as p:
        R = p.map(one, todo)
    Fp, Wp, key, flat = [], [], {}, {}
    Wr = {n: DM._win(n) for n in (3000, 1000, 2000)}
    for t in (1000, 2000):
        for sp in DM.SPL:
            b = DM.build(sp, t); d = DM.load(sp, t)
            si, ti, part = b['si'], b['ti'], b['part']; tl = ti - b['n_open']
            idx = {}
            for nm, rows, loc, dom in (('s', si, si, 3000), ('a', ti[part == 0], tl[part == 0], t), ('e', ti[part == 1], tl[part == 1], t)):
                W, rec, rev = Wr[dom]
                r = []
                for k, l in zip(rows, loc):
                    assert rec[l] == b['meta']['record'][k] and rev[l] == b['meta']['rev0'][k]
                    kk = (dom, int(l))
                    if kk not in key:
                        key[kk] = len(Fp); Fp.append(b['X'][k]); Wp.append(W[l])
                    r.append(key[kk])
                idx[nm] = np.array(r)
            P = np.array(Fp)
            for nm, ref in (('s', d['Xs']), ('a', d['Xa']), ('e', d['Xe'])):
                base = P[idx['s']] if nm == 's' else P[idx['a']]
                mu, sd = base.mean(0), base.std(0); sd[sd == 0] = 1
                assert np.array_equal((P[idx[nm]] - mu) / sd, ref), (t, sp, nm)
            u = f'g3000to{t}_{sp}'
            for k, v in dict(s=idx['s'], a=idx['a'], e=idx['e'], ys=d['ys'], lab=d['lab'], ya=d['ya'], ye=d['ye']).items():
                flat[f'{u}|{k}'] = v
            for (tt, ss, s, fin, pa, ku) in R:
                if tt == t and ss == sp:
                    flat[f'{u}|final_v2_s{s}'] = np.asarray(fin, np.int64); flat[f'{u}|pa_v2_s{s}'] = np.asarray(pa, np.int64)
                    flat[f'{u}|K_u_s{s}'] = np.int64(ku)
    units = sorted(set(k.split('|')[0] for k in flat))
    os.makedirs('/projects/sandbox/r1/data', exist_ok=True)
    np.savez_compressed('/projects/sandbox/r1/data/ab_gearm.npz', F=np.array(Fp), W=np.array(Wp), units=np.array(units), **flat)
    print('v2 == runs_a2gear for all 36; units', len(units), 'pool', np.array(Fp).shape, round(time.time() - t0), 's')
