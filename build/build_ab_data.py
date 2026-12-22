"""Build the ab-gpu data package (sandbox). Per dataset (pump, motor): a pool of logged hand-feature rows (float64,
kept features) and raw windows (float16; pump 4 x 2048 time windows, motor 3 x 2048 decimated angle windows), and
per unit (task, split) the row indices of S / T_adapt / T_eval, labels, the labelled mask, and v2's CPU outputs
(final, pa, K_u for seeds 0-2, from ac-dev/runs_a and motor/runs_diag). Checks: standardising the pool rows exactly as
the loaders do reproduces the loaders' d arrays bit for bit."""
import json, os, sys
import numpy as np
sys.dont_write_bytecode = True
for p in ('/projects/sandbox/ac-dev', '/projects/sandbox/motor', '/projects/sandbox/cnn-enc', '/projects/sandbox/feat-cs-v1',
          '/projects/sandbox/confirm75', '/projects/sandbox/v33-cs'):
    sys.path.insert(0, p)
OUT = '/projects/sandbox/ab-gpu/data'
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']


def std(Xs, Xa, Xe):
    ms_, ss_ = Xs.mean(0), Xs.std(0); ss_[ss_ == 0] = 1
    ma_, sa_ = Xa.mean(0), Xa.std(0); sa_[sa_ == 0] = 1
    return (Xs - ms_) / ss_, (Xa - ma_) / sa_, (Xe - ma_) / sa_


def pump():
    import common_ac as C, baseline as BL, run75
    pools = {}
    # feature sources: 'cs' = feat-cs-v1 pool (100 / 50), '75' = feat-cs75-v1 pool (100 / 75)
    def logged(Fall, names):
        cols = [names.index(n) for n in BL.kept]
        X = Fall[:, cols].copy()
        for j, n in enumerate(BL.kept):
            if n in BL.LOGSET:
                X[:, j] = np.log(X[:, j])
        return X
    src = {'cs': (logged(BL.F_all, BL.names), '/projects/sandbox/data-cs-v1/splits/cs_{}.npz'),
           '75': (logged(run75._F['F'], list(run75._F['names'])), '/projects/sandbox/data-cs75-v1/splits/cs75_{}.npz')}
    rows_F, rows_W, key2row, units = [], [], {}, {}
    for task, tag in (('100to50', 'cs'), ('100to75', '75')):
        Fx, pat = src[tag]
        for sp in SPL:
            s = np.load(pat.format(sp))
            part = np.asarray(s['part_tgt'])
            pi_s, pi_t = s['meta_src']['pool_index'], s['meta_tgt']['pool_index']
            Xw_s, Xw_t = np.asarray(s['X_src'], np.float32), np.asarray(s['X_tgt'], np.float32)
            idx = {}
            for nm, pis, Xw in (('s', pi_s, Xw_s), ('a', pi_t[part == 0], Xw_t[part == 0]), ('e', pi_t[part == 1], Xw_t[part == 1])):
                r = []
                for p, w in zip(pis, Xw):
                    k = (tag, int(p))
                    if k not in key2row:
                        key2row[k] = len(rows_F); rows_F.append(Fx[p]); rows_W.append(w.astype(np.float16))
                    r.append(key2row[k])
                idx[nm] = np.array(r, np.int64)
            d = C.load_task(task, sp)
            P = np.array(rows_F)
            Xs, Xa, Xe = std(P[idx['s']], P[idx['a']], P[idx['e']])
            assert np.array_equal(Xs, d['Xs']) and np.array_equal(Xa, d['Xa']) and np.array_equal(Xe, d['Xe']), (task, sp)
            u = dict(s=idx['s'], a=idx['a'], e=idx['e'], ys=d['ys'], lab=d['lab'], ya=d['ya'], ye=d['ye'])
            for seed in (0, 1, 2):
                z = np.load(f'/projects/sandbox/ac-dev/runs_a/{task}_{sp}_s{seed}.npz')
                o = json.load(open(f'/projects/sandbox/ac-dev/runs_a/{task}_{sp}_s{seed}.json'))
                u[f'final_v2_s{seed}'], u[f'pa_v2_s{seed}'] = z['final_v2'], z['pa_v2']
                u[f'K_u_s{seed}'] = np.int64(o['K_u'])
            units[f'{task}_{sp}'] = u
            print('pump', task, sp, 'ok', len(rows_F), flush=True)
    return np.array(rows_F), np.array(rows_W), units


def motor():
    import data_motor as DM
    DM.UNSEALED['ok'] = True
    rows_F, rows_W, key2row, units = [], [], {}, {}
    Wpool = {}
    for tgt in (1000, 3000):
        for sp in DM.SPL:
            b = DM.build(sp, tgt)
            W = DM.windows(sp, tgt)                       # zn applied; rebuild raw decimated for the pool
            ws = np.load(f'{DM.HERE}/win_motor_{DM.SRC}.npz'); wt = np.load(f'{DM.HERE}/win_motor_{tgt}.npz')
            si, ti, part = b['si'], b['ti'], b['part']; tl = ti - b['n_open']
            idx = {}
            for nm, rows_b, Wsrc, rows_w, dom in (('s', si, ws, si, 2000), ('a', ti[part == 0], wt, tl[part == 0], tgt),
                                                   ('e', ti[part == 1], wt, tl[part == 1], tgt)):
                need = [k for k in rows_w if (dom, int(k)) not in key2row]
                if need:
                    dec = DM._dec(Wsrc['W'][np.array(need)])
                    for k, w in zip(need, dec):
                        key2row[(dom, int(k))] = len(rows_F); rows_W.append(w.astype(np.float16))
                        rows_F.append(None)
                r = []
                for kb, kw in zip(rows_b, rows_w):
                    q = key2row[(dom, int(kw))]
                    if rows_F[q] is None:
                        rows_F[q] = b['X'][kb]
                    else:
                        assert np.array_equal(rows_F[q], b['X'][kb])
                    r.append(q)
                idx[nm] = np.array(r, np.int64)
            d = DM.load(sp, tgt)
            P = np.array(rows_F)
            Xs, Xa, Xe = std(P[idx['s']], P[idx['a']], P[idx['e']])
            assert np.array_equal(Xs, d['Xs']) and np.array_equal(Xa, d['Xa']) and np.array_equal(Xe, d['Xe']), (tgt, sp)
            Wr = np.array(rows_W)
            import v40
            for nm in 'sae':                               # windows: zn(float16 pool) vs zn(float32) -- close, not equal
                assert np.abs(v40.zn(Wr[idx[nm]].astype(np.float32)) - W[nm]).max() < 0.05
            u = dict(s=idx['s'], a=idx['a'], e=idx['e'], ys=d['ys'], lab=d['lab'], ya=d['ya'], ye=d['ye'])
            for seed in (0, 1, 2):
                z = np.load(f'/projects/sandbox/motor/runs_diag/{tgt}_{sp}_s{seed}.npz')
                u[f'final_v2_s{seed}'], u[f'pa_v2_s{seed}'], u[f'K_u_s{seed}'] = z['final_v2'], z['pa_v2'], np.int64(z['K_u'])
            units[f'2000to{tgt}_{sp}'] = u
            print('motor', tgt, sp, 'ok', len(rows_F), flush=True)
    return np.array(rows_F), np.array(rows_W), units


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for name, fn in (('pump', pump), ('motor', motor)):
        Fp, Wp, units = fn()
        flat = {f'{u}|{k}': v for u, D in units.items() for k, v in D.items()}
        np.savez_compressed(f'{OUT}/ab_{name}.npz', F=Fp, W=Wp, units=np.array(sorted(units)), **flat)
        print(name, Fp.shape, Wp.shape, os.path.getsize(f'{OUT}/ab_{name}.npz') / 2 ** 20, 'MB', flush=True)
