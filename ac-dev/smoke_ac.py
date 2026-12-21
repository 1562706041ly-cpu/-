import sys, time, numpy as np, warnings
sys.path.insert(0, '/projects/sandbox/ac-dev')
import common_ac as C
from common_ac import v41, v33, torch
torch.set_num_threads(1)
warnings.simplefilter('ignore')
for task in C.TASKS:
    d = C.load_task(task, 'C1_folda')
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    a, fa, ia = v41.method_v1_full(*X3, d, 0)
    b, fb, ib = C.method_orig(*X3, d, 0)
    assert np.array_equal(fa, fb) and np.array_equal(ia['pa'], ib['pa']), task
    print(task, 'method_orig == v41.method_v1_full', a['eval']['H'], b['eval']['H'])
# run_v2 vs stored v2 predictions (mt task, seed 0)
t = time.time()
task = '50to100'; d = C.load_task(task, 'C1_folda')
r = C.run_v2(d, 0, C.method_orig)
z = np.load(f'/projects/sandbox/data-cs-mt/runs/{task}_C1_folda_s0_preds.npz')
print('run_v2 == stored v2:', np.array_equal(r['final'], z['v2']), 'v1:', np.array_equal(r['v1_final'], z['v1']), round(time.time() - t), 's')
# C on the closed scenario
dc = C.subset_target(d, d['known'])
rc = C.run_v2(dc, 0, C.method_C_full); ro = C.run_v2(dc, 0, C.method_orig)
M = lambda f, n: C.metrics(f, dc['ye'], dc['known'], dc['unknown'], n)
print('closed v2 ', M(ro['final'], ro['info']['n_unk']))
print('closed v2C', M(rc['final'], rc['info']['n_unk']), rc['res']['diag']['c_log'])
# re-standardisation identity: subset with all classes == original
da = C.subset_target(d, d['known'] + d['unknown'])
print('subset(all) max diff', float(np.abs(da['Xa'] - d['Xa']).max()), float(np.abs(da['Xe'] - d['Xe']).max()))
