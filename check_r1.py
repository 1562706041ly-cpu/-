import sys, time, json, numpy as np, warnings, torch
warnings.simplefilter('ignore'); sys.path.insert(0, '/projects/sandbox/r1/code')
import ab_r1 as Q, ab_run as R, ab_frozen as AF
torch.set_num_threads(1); D = '/projects/sandbox/r1/data'
# 1. load_unit == frozen loader on pump / motor / hust (motor key) units
for u in ('100to50_C1_folda', '2000to3000_R2'):
    a = Q.load_unit(D, u); R._DATA.clear(); b = R.load_unit(D, u); Q.R._DATA.clear()
    assert all(np.array_equal(a[1][k], b[1][k]) for k in ('Xs', 'Xa', 'Xe', 'ys', 'ye')), u
print('load_unit equal to frozen loader: ok')
# 2. X loss with all positives allowed == frozen supcon
torch.manual_seed(0); h = torch.randn(40, 32); y = torch.randint(0, 4, (40,)); a = torch.rand(40) + .5
dom = torch.randint(0, 2, (40,)); kn = torch.tensor([], dtype=torch.long)
print('supcon_x (no known labels) == supcon:', torch.allclose(Q.supcon_x(h, y, a, dom, kn), AF.supcon(h, y, a, torch.ones(40, 40))))
# 3. D tying: one shared parameter set, separate running stats
enc = R.AugEnc(AF.SpecEnc(4, np.zeros((1, 4, 1025)), np.ones((1, 4, 1025))), False); import copy; et = copy.deepcopy(enc); Q.tie(enc, et)
ps = {id(p) for p in enc.parameters()}; pt = {id(p) for p in et.parameters()}
print('D: shared params', ps == pt, '| separate BN buffers', all(x.data_ptr() != y.data_ptr() for x, y in zip(enc.buffers(), et.buffers()) if x.numel() > 1))
# 4. base arm through ab_r1.job == ab_run.job (same seed, 5 steps)
AF.STEPS = 5
o1 = Q.job(D, '/tmp/r1a', '100to75_C2_folda', 0, 'base'); Q.R._DATA.clear()
o2 = R.job(D, '/tmp/r1b', '100to75_C2_folda', 0, 'base')
print('base via ab_r1 == ab_run:', o1['alpha'] == o2['alpha'] and o1['plcat_own'] == o2['plcat_own'])
# 5. smoke every arm on one unit of each dataset
for u in ('100to50_C1_folda', '2000to1000_R0', 'g3000to2000_G3', 'h40to70_T1'):
    for arm in ('P', 'D', 'X', 'base'):
        t = time.time(); o = Q.job(D, '/tmp/r1c', u, 0, arm)
        print(f'  smoke {u} {arm}: loss {[round(x, 2) for x in o["loss_end"]]} {time.time() - t:.1f}s', flush=True)
