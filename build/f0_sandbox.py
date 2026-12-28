import sys, io, contextlib, json, numpy as np
sys.path[:0] = ['/projects/sandbox/n1/code', '/projects/sandbox/m1', '/projects/sandbox/ac-dev', '/projects/sandbox/mcc5', '/projects/sandbox/motor', '/projects/sandbox/hust', '/projects/sandbox/feat-cs-v1']
import n1_common as NC
with contextlib.redirect_stdout(io.StringIO()):
    import run_m1 as M
    from common_ac import v33
z, units = NC.load_units('/projects/sandbox/n1/data/units_n1.npz')
B = json.load(open('/projects/sandbox/n1/build/base/n1a.json'))
diff = []
for ui, unit in enumerate(units):
    u = NC.unit_rec(z, unit)
    with contextlib.redirect_stdout(io.StringIO()): d = M.load(unit)
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    for s in (0, 1, 2):
        f = NC.f0_rec(z, unit, s)
        fin, n_unk, rho = NC.merge_in(X3[0], X3[1], u, f)
        assert np.array_equal(fin, f['final_f0'])
        o = NC.evaluate(fin, n_unk, u); o['scale'] = NC.scale_diag(X3[0], X3[1], u, f, rho); o['auroc_cross'] = NC.auroc_cross(X3[1], u, f, [3031, ui, s])
        p3 = json.load(open(f'/projects/sandbox/p3/runs/{unit}_s{s}.json'))
        assert all(abs(o[m] - p3['F0'][m]) < 1e-12 for m in ('H', 'acc_unknown_clu', 'ari', 'kerr'))
        B[unit][str(s)]['F0'] = o
        a, b = B[unit][str(s)]['N1A']['clu_cond'], p3['A']['OE']['clu_cond']
        diff.append(None if a is None or b is None else a - b)
json.dump(B, open('/projects/sandbox/n1/build/base/base_n1.json', 'w'), default=float)
dd = np.array([x for x in diff if x is not None])
print('N1A(f16) - P3 M-OE(f64), A_cond per run: n', len(dd), 'identical', int((dd == 0).sum()), 'max |diff|', float(np.abs(dd).max()))
