# consistency-only smoke: F0 equals p1 F0 bit-for-bit; W2 isolation asserted inside job. No metrics printed.
import json, sys, time, io, contextlib
sys.path.insert(0, '/projects/sandbox/p2'); import run_p2 as R
with contextlib.redirect_stdout(io.StringIO()):
    import run_m1 as M
U = M.units()
for ui in (0, 12, 24, 36, 48):
    t = time.time(); o = R.job((ui, U[ui], 0), smoke=True)
    p1 = json.load(open(f'/projects/sandbox/p1/runs/{U[ui]}_s0.json'))['var']['F0']
    ok = all(abs(o['var']['F0'][m] - p1[m]) < 1e-12 for m in p1)
    same = all(o['var'][a][m] == o['var']['F0'][m] for a in ('W2S', 'W2W') for m in ('H', 'acc_known', 'rec_unknown'))
    print(U[ui], 'F0==p1:', ok, 'W2 decision==F0:', same, f'{time.time()-t:.0f}s')
