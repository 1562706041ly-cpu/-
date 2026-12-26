"""k4: run OVANet and DCC on the 6 splits, seeds 0-2 = 36 runs, one subprocess per run
(cmp_run2.py). Resumable: a run with runs_k4/<tag>/pred_cmp.npz is skipped. A failed run is logged and the batch goes on.
Usage: python run_bl3.py <split folder> [--smoke N] [--methods ovanet,dcc]"""
import argparse, glob, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument('data'); ap.add_argument('--smoke', type=int, default=0)
ap.add_argument('--methods', default='ovanet,dcc'); ap.add_argument('--root', default=os.path.join(HERE, 'runs_k4'))
A = ap.parse_args()
files = sorted(glob.glob(os.path.join(A.data, 'k4_*_f16.npz')))
if len(files) != 6 and not A.smoke:
    sys.exit(f'STOP: expected 6 split files in {A.data}, found {len(files)}')
units = [os.path.basename(f)[3:-8] for f in files]
if A.smoke:
    units = [u for u in units if u in ('K0_folda',)]
jobs = [(m, u, s) for m in A.methods.split(',') for s in ((0,) if A.smoke else (0, 1, 2)) for u in units]
todo = [j for j in jobs if not os.path.exists(os.path.join(A.root, f'K4_{j[0].upper()}_{j[1]}_s{j[2]}', 'pred_cmp.npz'))]
print(f'jobs {len(jobs)}, to run {len(todo)}', flush=True)
os.makedirs(A.root, exist_ok=True)
t0 = time.time(); fails = 0
for k, (m, u, s) in enumerate(todo, 1):
    tag = f'K4_{m.upper()}_{u}_s{s}'
    cmd = [sys.executable, os.path.join(HERE, 'cmp_run2.py'), '--method', m, '--data', os.path.join(A.data, f'k4_{u}_f16.npz'),
           '--seed', str(s), '--tag', tag, '--out-root', A.root, '--device', os.environ.get('PUMP_DEVICE', 'cuda')]
    if A.smoke:
        cmd += ['--smoke-steps', str(A.smoke)]
    ts = time.time()
    with open(os.path.join(A.root, f'log_{tag}.txt'), 'w') as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    el = time.time() - t0
    ok = r.returncode == 0 and os.path.exists(os.path.join(A.root, tag, 'pred_cmp.npz'))
    fails += not ok
    print(f'[{k}/{len(todo)}] {tag}: {"ok" if ok else "FAILED (see log)"} {time.time() - ts:.0f}s  '
          f'(elapsed {el / 60:.1f} min, left ~{el / k * (len(todo) - k) / 60:.0f} min)', flush=True)
print('done', round((time.time() - t0) / 60, 1), 'min, failed', fails, flush=True)
