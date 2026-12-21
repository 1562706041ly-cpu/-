"""Direction C, development on the centrifugal pump (register_ac_motor.md section 3).
Job = (task, split, seed 0-9, scenario): scenario 'open' (2 known + 3 unknown), 'closed' (known only),
'u0' / 'u1' / 'u2' (2 known + the i-th unknown class). Per job: v1, v1+C (round 0), v2, v2+C (two v2 trainings).
Usage: python run_c.py a:b   (job slice; 6 processes, 1 thread; finished jobs skipped)"""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = f'{HERE}/runs_c'
SCEN = ('open', 'closed', 'u0', 'u1', 'u2')


def job(a):
    task, sp, seed, scen = a
    import torch
    torch.set_num_threads(1)
    import common_ac as C
    t0 = time.time()
    d = C.load_task(task, sp)
    if scen == 'closed':
        d = C.subset_target(d, list(d['known']))
    elif scen != 'open':
        d = C.subset_target(d, list(d['known']) + [d['unknown'][int(scen[1])]])
    out = dict(task=task, split=sp, seed=seed, scenario=scen, n_a=int(len(d['ya'])), n_e=int(len(d['ye'])))
    M = lambda f, n: C.metrics(f, d['ye'], d['known'], d['unknown'], n)
    r0 = C.run_v2(d, seed, C.method_orig)
    rc = C.run_v2(d, seed, C.method_C_full)
    out['v1'] = M(r0['v1_final'], r0['v1_info']['n_unk'])
    out['v1C'] = M(rc['v1_final'], rc['v1_info']['n_unk'])
    out['v2'] = M(r0['final'], r0['info']['n_unk'])
    out['v2C'] = M(rc['final'], rc['info']['n_unk'])
    out['v1C_log'] = rc['v1']['diag']['c_log']
    out['v2C_log'] = rc['res']['diag']['c_log']
    out['t'] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(f'{OUT}/{task}_{sp}_s{seed}_{scen}.npz', v1=r0['v1_final'], v1C=rc['v1_final'],
                        v2=r0['final'], v2C=rc['final'], ye=d['ye'])
    json.dump(out, open(f'{OUT}/{task}_{sp}_s{seed}_{scen}.json', 'w'), default=float)
    return task, sp, seed, scen, round(out['t'])


def all_jobs():
    from common_ac import TASKS, SPL
    return [(t, sp, s, sc) for sc in SCEN for t in TASKS for sp in SPL for s in range(10)]


if __name__ == '__main__':
    import multiprocessing as mp
    todo = all_jobs()
    if len(sys.argv) > 1:
        a, b = (int(v) for v in sys.argv[1].split(':')); todo = todo[a:b]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/{x[0]}_{x[1]}_s{x[2]}_{x[3]}.json')]
    print('todo', len(todo), time.strftime('%H:%M:%S'), flush=True)
    with mp.get_context('spawn').Pool(6) as p:
        for res in p.imap_unordered(job, todo):
            print(*res, time.strftime('%H:%M:%S'), flush=True)
