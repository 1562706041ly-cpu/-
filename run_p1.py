import json, os, sys, time, io, contextlib
import numpy as np
sys.dont_write_bytecode = True
sys.path[:0] = ['/projects/sandbox/m1', '/projects/sandbox/ac-dev', '/projects/sandbox/mcc5', '/projects/sandbox/motor', '/projects/sandbox/hust', '/projects/sandbox/feat-cs-v1']
OUT = '/projects/sandbox/p1/runs'

def names(unit):
    if unit.startswith('100to'):
        import baseline as BL; return list(BL.kept)
    if unit.startswith('2000to'):
        import data_motor as D; return D.kept_features()
    if unit.startswith('g3000to'):
        import data_m as D; return D.kept_features()
    if unit.startswith('h40to'):
        import data_hust as D; return D.kept_features()
    import data_mcc5 as D; return D.kept_features()

def ftype(n, pump):
    if pump:
        g = n[0]; return {'a': 'time', 'b': 'time', 'c': 'spectrum', 'd': 'spectrum', 'e': 'envelope'}.get(g, 'other')
    if any(k in n for k in ('_rms', '_ptp', '_kurt', '_skew', '_crest', '_impulse', '_shape')): return 'time'
    if '_ord' in n or '_psd' in n: return 'spectrum'
    if '_env' in n: return 'envelope'
    return 'other'

def job(a):
    ui, unit, seed = a
    with contextlib.redirect_stdout(io.StringIO()):
        import run_m1 as M
        import common_ac as C
        from common_ac import v33, v34
    from sklearn.metrics import adjusted_rand_score
    d = M.load(unit); nm = names(unit); D_ = d['Xs'].shape[1]; assert len(nm) == D_, (unit, len(nm), D_)
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    res, _, info = C.method_orig(*X3, d, seed)
    pa = info['pa']; w = C.v41.confidence(X3[1], info['cent'])
    s = np.zeros(D_)
    for c in d['known']:
        mt = (pa == c) & (w >= np.median(w)); ms = d['lab'] & (d['ys'] == c)
        if mt.sum() < 5: continue
        q75, q25 = np.percentile(d['Xs'][ms], [75, 25], 0); iqr = q75 - q25
        diff = np.abs(np.median(d['Xa'][mt], 0) - np.median(d['Xs'][ms], 0))
        s += np.where(iqr > 0, diff / np.maximum(iqr, 1e-12), 0.0)
    s /= len(d['known'])
    order = np.argsort(s, kind='stable'); h = D_ // 2
    subsets = {'F0': np.arange(D_), 'F1': np.sort(order[:h]), 'F2': np.sort(order[h:])}
    for r in range(20):
        subsets[f'F3_{r}'] = np.sort(np.random.default_rng([2028, ui, seed, r]).choice(D_, h, replace=False))
    out = dict(unit=unit, seed=seed, D=D_, var={}, stable_types={}, all_types={})
    pump = unit.startswith('100to')
    for t in ('time', 'spectrum', 'envelope', 'other'):
        out['stable_types'][t] = int(sum(ftype(nm[j], pump) == t for j in subsets['F1']))
        out['all_types'][t] = int(sum(ftype(n, pump) == t for n in nm))
    for k, cols in subsets.items():
        dd = dict(d, Xs=d['Xs'][:, cols], Xa=d['Xa'][:, cols], Xe=d['Xe'][:, cols])
        S = v33.deshift(dd['Xs'], dd['Xa'], dd['Xe'])
        r_, final, inf = C.method_orig(*S, dd, seed)
        ev = C.metrics(final, d['ye'], d['known'], d['unknown'], inf['n_unk'])
        ev['ari'] = float(adjusted_rand_score(d['ye'], final))
        ev['kerr'] = abs(inf['n_unk'] - 3)
        rho, _ = v34.rho_source(S[0], dd, seed)
        rng = np.random.default_rng(0); cap = lambda Y: Y[rng.choice(len(Y), min(300, len(Y)), replace=False)]
        ev['shift'] = float(np.mean([v33.energy(cap(S[0][d['lab'] & (d['ys'] == c)]), cap(S[1][d['ya'] == c])) for c in d['known']]) / rho)
        out['var'][k] = {m: ev[m] for m in ('H', 'acc_known', 'rec_unknown', 'acc_unknown_clu', 'nmi', 'ari', 'kerr', 'shift')}
    if seed == 0 and ui == 0: pass
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f'{OUT}/{unit}_s{seed}.json', 'w'), default=float)
    return unit, seed

if __name__ == '__main__':
    import multiprocessing as mp
    with contextlib.redirect_stdout(io.StringIO()):
        import run_m1 as M
    U = M.units()
    todo = [(i, u, s) for s in (0, 1, 2) for i, u in enumerate(U) if not os.path.exists(f'{OUT}/{u}_s{s}.json')]
    print('todo', len(todo), flush=True)
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo): pass
    print('done', len(os.listdir(OUT)))
