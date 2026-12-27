# consistency only: F0 equals p2 F0; isolation asserted in job; grids equal across domains by construction; no metrics printed
import json, sys, time, io, contextlib
sys.path.insert(0, '/projects/sandbox/p3'); import run_p3 as R
with contextlib.redirect_stdout(io.StringIO()):
    import run_m1 as M
U = M.units()
for ui in (0, 12, 24, 36, 48):
    t = time.time(); o = R.job((ui, U[ui], 0), smoke=True)
    p2 = json.load(open(f'/projects/sandbox/p2/runs/{U[ui]}_s0.json'))['var']['F0']
    ok = all(abs(o['F0'][m] - p2[m]) < 1e-12 for m in ('H', 'acc_known', 'rec_unknown', 'acc_unknown_clu', 'nmi', 'ari', 'kerr'))
    print(U[ui], 'F0==p2:', ok, 'A dims:', None if o['A'] is None else o['A']['dims'], 'B ok:', o['B']['k10'] is not None, f'{time.time()-t:.0f}s')
