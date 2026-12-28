# consistency-only smoke (sandbox CPU, few steps): finite losses, lambda calibration recorded, decision unchanged
# (asserted inside merge_in), dedup/unique fraction recorded. No accuracy is printed.
import sys, time, numpy as np, torch
sys.path.insert(0, '/projects/sandbox/n1/code'); import n1_train as T, n1_common as NC
torch.set_num_threads(4)
Z, units = NC.load_units('/projects/sandbox/n1/data/units_n1.npz')
SPEC = {t: np.load(f'/projects/sandbox/n1/data/spec_{t}_f16.npy', mmap_mode='r') for t in T.TASKS}
dev = torch.device('cpu')
for unit, arm in (('h40to20_T0', 'C'), ('h40to20_T0', 'B'), ('g3000to1000_G0', 'C'), ('100to50_C1_folda', 'C'), ('2000to1000_R0', 'C')):
    t = time.time(); r = T.run_job(unit, units.index(unit), 0, arm, Z, SPEC, dev, None, None, steps=6, log=lambda m: None)
    d = r['diag'][0]
    print(unit, arm, 'lam_cal', r['lam_cal'], 'lam_used', r['lam_used'], 'l_con', round(d['l_con'], 3), 'l_phys', d['l_phys'],
          'cos', d['cos'], 'R_grad', d['R_grad'], 'anchors', d['n_anchor_valid'], 'uniq', round(r['uniq_frac_mean'], 3),
          'groups', r['n_groups'], f'{time.time() - t:.0f}s', flush=True)
