"""cmp-feat batch: one job = (task, split, seed), all 6 baselines. Results -> runs/<task>_<split>_s<seed>.json."""
import json, os, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/cmp-feat')
OUT = '/projects/sandbox/cmp-feat/runs'
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']


def job(a):
    task, sp, seed = a
    import feat_baselines as FB
    t0 = time.time()
    out = {m: FB.run_one(m, sp, task, seed) for m in FB.METHODS}
    out['t'] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f'{OUT}/{task}_{sp}_s{seed}.json', 'w'))
    return task, sp, seed, round(out['t'])


if __name__ == '__main__':
    import multiprocessing as mp
    todo = [(t, sp, s) for t in ('50', '75') for sp in SPL for s in (0, 1, 2)]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/{x[0]}_{x[1]}_s{x[2]}.json')]
    print('todo', len(todo), time.strftime('%H:%M:%S'), flush=True)
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            print(*r, time.strftime('%H:%M:%S'), flush=True)
