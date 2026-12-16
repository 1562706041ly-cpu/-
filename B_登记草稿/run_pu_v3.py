"""pu-v3 (register_pu_v3.md): frozen method v3 (v110 'RL-1' + v91.sr, read-only) on the 4 Paderborn splits, seeds 0-9.
Only change: every frozen module reads data through v33.load, which is replaced by pu_data.load (same as pu-v1).
Check per run: round-0 (= method v1) evaluation equals the stored pu-v1 result. v2 numbers are read from pu-v1/runs."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
for p in ('/projects/sandbox/v41r-cs', '/projects/sandbox/v110', '/projects/sandbox/pu-v1'):
    sys.path.insert(0, p)
import v41                                                     # noqa: E402
from v41 import v33, torch                                     # noqa: E402
import pu_data as PD                                           # noqa: E402

OUT = '/projects/sandbox/pu-v3/runs'


def job(a):
    sp, seed = a
    torch.set_num_threads(1)
    v33.load = PD.load
    import v110
    t0 = time.time()
    o3 = v110.run_job(sp, seed, ('RL-1',))
    ref = json.load(open(f'/projects/sandbox/pu-v1/runs/{sp}_s{seed}.json'))
    assert all(o3['round0'][k] == ref['v1'][k] for k in ref['v1']), (sp, seed)
    out = dict(split=sp, seed=seed, v1=ref['v1'], v2=ref['v2'], v3=o3['RL-1']['final_eval'],
               v3_rounds=o3['RL-1']['rounds'], t=time.time() - t0)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f'{OUT}/{sp}_s{seed}.json', 'w'), default=float)
    return sp, seed, round(out['t'])


if __name__ == '__main__':
    import multiprocessing as mp
    todo = [(sp, s) for sp in PD.SPL for s in range(10)]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/{x[0]}_s{x[1]}.json')]
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            print(*r, flush=True)
