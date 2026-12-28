"""Sandbox only. Builds the N1 data package: spectra (same code as P3: run_p3.amp / pump_env / to_grid / time_grid),
per-unit indices + labels + hand features (teacher), and the frozen F0 decision per (unit, seed)."""
import os, sys, io, contextlib, json, time
import numpy as np
sys.dont_write_bytecode = True
sys.path[:0] = ['/projects/sandbox/p3', '/projects/sandbox/n1/code', '/projects/sandbox/m1', '/projects/sandbox/ac-dev',
                '/projects/sandbox/mcc5', '/projects/sandbox/motor', '/projects/sandbox/hust', '/projects/sandbox/feat-cs-v1']
import run_p3 as R3
OUT = '/projects/sandbox/n1/data'

def task_of(u):
    if u.startswith('100to'): return u[:7]
    if u.startswith('2000to'): return 'motor'
    if u.startswith('g3000'): return 'gearm'
    return u.split('_')[0]                     # h40to20 / h40to70

def main(dtype):
    with contextlib.redirect_stdout(io.StringIO()):
        import run_m1 as M, common_ac as C
        from common_ac import v33
        import n1_common as NC
    units = [u for u in M.units() if not u.startswith('mcc5H')]
    assert len(units) == 48
    tasks = {}
    for u in units: tasks.setdefault(task_of(u), []).append(u)
    U = {}; rep = {}
    for t, us in tasks.items():
        k, (z, W, E, mapped) = R3.pool(us[0])
        dom = {}
        for u in us:
            for p in 'sae':
                for r in z[f'{u}|{p}']:
                    dd = 's' if p == 's' else 't'
                    assert dom.setdefault(int(r), dd) == dd
        rows = np.array(sorted(dom)); pos = {r: i for i, r in enumerate(rows)}
        if k in ('100to', 'h40'):
            fs, fr_s, fr_t, grid = R3.time_grid(us[0])
            X = []
            for dd, fr in (('s', fr_s), ('t', fr_t)):
                rr = np.array([r for r in rows if dom[r] == dd])
                x = W[rr].astype(np.float64)
                e = R3.pump_env(x, fs) if k == '100to' else E[rr].astype(np.float64)
                X.append((rr, np.concatenate([R3.to_grid(R3.amp(x), fr, fs, 2048, grid), R3.to_grid(R3.amp(e), fr, fs, 2048, grid)], 1)))
            XX = np.zeros((len(rows),) + X[0][1].shape[1:])
            for rr, v in X: XX[[pos[r] for r in rr]] = v
        else:
            assert mapped[rows].all()
            XX = np.concatenate([R3.amp(W[rows]), R3.amp(E[rows])], 1)
        X16 = XX.astype(np.float16); X32 = XX.astype(np.float32)
        rep[t] = dict(rows=len(rows), shape=list(X16.shape), max_abs_err_f16=float(np.abs(X16.astype(np.float64) - XX).max()),
                      max_rel_err_f16=float((np.abs(X16.astype(np.float64) - XX) / np.maximum(np.abs(XX), 1e-6)).max()),
                      finite=bool(np.isfinite(X16).all()))
        np.save(f'{OUT}/spec_{t}_f16.npy', X16); np.save(f'/projects/sandbox/n1/build/spec_{t}_f32.npy', X32)
        print(t, rep[t], flush=True)
        for u in us:
            with contextlib.redirect_stdout(io.StringIO()): d = M.load(u)
            X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
            e = dict(task=t, pos_s=np.array([pos[int(r)] for r in z[f'{u}|s']]), pos_a=np.array([pos[int(r)] for r in z[f'{u}|a']]),
                     pos_e=np.array([pos[int(r)] for r in z[f'{u}|e']]), ys=d['ys'], lab=d['lab'], ya=d['ya'], ye=d['ye'],
                     known=np.array(d['known']), unknown=np.array(d['unknown']), hand_a=X3[1].astype(np.float32))
            # index check: P3 views == spectra rows of this package (P3 computed per unit)
            assert np.array_equal(z[f'{u}|ya'], d['ya'])
            for seed in (0, 1, 2):
                _, final, inf = C.method_orig(*X3, d, seed)
                la, cent, ot, pa = inf['la'], inf['cent'], inf['vmap'], inf['pa']
                pe = v33.nearest(X3[2], cent); otv = np.full(NC.K, -1); [otv.__setitem__(int(q), int(c)) for q, c in ot.items()]
                sub = NC.sub_idx(la, seed)
                e[f's{seed}_la'], e[f's{seed}_pe'], e[f's{seed}_ot'], e[f's{seed}_pa'] = la.astype(np.int16), pe.astype(np.int16), otv, pa.astype(np.int16)
                e[f's{seed}_final'] = final.astype(np.int16)
                e[f's{seed}_sub'] = np.concatenate(sub); e[f's{seed}_suboff'] = np.cumsum([0] + [len(s) for s in sub])
            U[u] = e
    flat = {f'{u}|{k}': v for u, e in U.items() for k, v in e.items()}
    np.savez_compressed(f'{OUT}/units_n1.npz', units=np.array(units), **flat)
    json.dump(rep, open('/projects/sandbox/n1/build/spec_report.json', 'w'), indent=1)

if __name__ == '__main__':
    t0 = time.time(); main(None); print('done', round(time.time() - t0), 's')
