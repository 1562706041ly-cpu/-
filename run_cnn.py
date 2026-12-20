import json, os, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/cnn-enc')
OUT = '/projects/sandbox/cnn-enc/runs'
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
def job(a):
    import cnn_arms as A
    out = A.run_job(*a)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f'{OUT}/{a[0]}_{a[1]}_s{a[2]}.json', 'w'), default=float)
    return a, round(out['t'])
if __name__ == '__main__':
    import multiprocessing as mp
    todo = [(t, sp, s) for t in ('50', '75') for sp in SPL for s in (0, 1, 2)]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/{x[0]}_{x[1]}_s{x[2]}.json')]
    print('todo', len(todo), time.strftime('%H:%M:%S'), flush=True)
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            print(*r, time.strftime('%H:%M:%S'), flush=True)
