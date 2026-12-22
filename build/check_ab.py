import sys, json, time, numpy as np, warnings
warnings.simplefilter('ignore')
sys.path.insert(0, '/projects/sandbox/ab-gpu/code')
for p in ('/projects/sandbox/ac-dev', '/projects/sandbox/cnn-enc', '/projects/sandbox/motor'):
    sys.path.insert(0, p)
import torch; torch.set_num_threads(1)
import ab_run as R, ab_frozen as AF
D = '/projects/sandbox/ab-gpu/data'
# 2. training loop equivalence (CPU, float32 sandbox windows, 20 steps)
import cnn_arms as A, common_ac as C
from common_ac import v41
v41.STEPS = 20; AF.STEPS = 20
d = C.load_task('100to75', 'C2_folda'); _, W = A.load('C2_folda', '75')
ref = A.arm_pl(d, W, 0, 'cat')['final']
own = R.train_plcat(d, W, 0, False, 0.0)[0]
print('base arm == cnn_arms.arm_pl (20 steps):', all(own[m] == ref[m] for m in AF.METRICS), {m: (own[m], ref[m]) for m in AF.METRICS}, flush=True)
# 3. smoke: all arms, 5 steps, one pump + one motor unit
AF.STEPS = 5
for u in ('100to50_C1_folda', '2000to3000_R2'):
    for arm in R.ARMS:
        t = time.time(); o = R.job(D, '/projects/sandbox/ab-gpu/smoke', u, 0, arm)
        print(u, arm, 'alpha*', o['alpha_star'], 'loss', [round(x, 3) for x in o['loss_end']], round(time.time() - t, 1), 's', flush=True)
