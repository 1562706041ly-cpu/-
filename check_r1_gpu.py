"""Environment + speed check (nothing kept): 5-step smoke of P / D / X / base on one unit of each of the 4 datasets,
then GPU seconds per training step for P / D / X (200 steps, pump unit). Usage: python check_r1_gpu.py <data folder>"""
import os, sys, time, shutil, tempfile
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy, torch
print('torch', torch.__version__, 'cuda available', torch.cuda.is_available(), flush=True)
if not torch.cuda.is_available():
    sys.exit('STOP: CUDA not available')
import ab_r1 as Q, ab_frozen as AF
Q.R.DEV = torch.device('cuda'); torch.set_num_threads(4)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
tmp = tempfile.mkdtemp(); AF.STEPS = 5
for u in ('100to50_C1_folda', '2000to1000_R0', 'g3000to2000_G3', 'h40to70_T1'):
    for arm in ('P', 'D', 'X', 'base'):
        t = time.time(); Q.job(sys.argv[1], tmp, u, 0, arm); print(f'smoke {u} {arm}: ok, {time.time() - t:.1f}s', flush=True)
shutil.rmtree(tmp)
AF.STEPS = 200
for arm in ('P', 'D', 'X'):
    ds, d, W, v2 = Q.load_unit(sys.argv[1], '100to50_C1_folda')
    torch.cuda.synchronize(); t = time.time()
    Q.train_arm(d, W, 0, arm)                       # 3 rounds x 200 steps + 3 decisions
    torch.cuda.synchronize(); s = time.time() - t
    print(f'speed {arm}: {s:.0f}s for 600 steps -> about {(s / 600 * 3000 + 10) / 60:.1f} min per job', flush=True)
open('check_PASS_r1.txt', 'w').write('ok\n'); print('CHECK PASSED', flush=True)
