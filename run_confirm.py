"""ab-confirm on HUST (register_ab_confirm.md). The frozen ab_run.py / ab_frozen.py are used UNCHANGED (sha256 equal
to code-ab-gpu). ab_run.load_unit maps every unit that does not start with '100to' to dataset key 'motor'; the HUST
package is therefore pre-loaded under that key. Arm = base only (selected in development). Seeds 0-2.
Usage: python run_confirm.py <folder with ab_hust.npz> <out folder> [--device cuda] [--steps N]"""
import argparse, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import ab_run as R, ab_frozen as AF
ap = argparse.ArgumentParser(); ap.add_argument('data'); ap.add_argument('out')
ap.add_argument('--device', default='cuda'); ap.add_argument('--steps', type=int, default=0)
A = ap.parse_args()
if A.device == 'cuda' and not torch.cuda.is_available():
    sys.exit('STOP: CUDA not available')
R.DEV = torch.device(A.device); torch.set_num_threads(4)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
if A.steps:
    AF.STEPS = A.steps
Z = dict(np.load(os.path.join(A.data, 'ab_hust.npz')))
R._DATA['motor'] = Z
units = [str(u) for u in Z['units']]
todo = [(u, s) for s in (0, 1, 2) for u in units if not os.path.exists(os.path.join(A.out, f'{u}_s{s}_base.json'))]
print(f'device {R.DEV}  units {len(units)}  jobs to run {len(todo)}', flush=True)
t0 = time.time()
for k, (u, s) in enumerate(todo, 1):
    o = R.job(A.data, A.out, u, s, 'base')
    el = time.time() - t0
    print(f'[{k}/{len(todo)}] {u} seed {s}: {o["t"]:.0f}s  (elapsed {el / 60:.1f} min, left ~{el / k * (len(todo) - k) / 60:.0f} min)', flush=True)
print('done', round((time.time() - t0) / 60, 1), 'min', flush=True)
