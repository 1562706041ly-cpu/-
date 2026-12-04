import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import multiprocessing as mp
import time
import enc

if __name__ == '__main__':
    arms = ['B', 'C', 'D', 'C_ns', 'B_ns']
    todo = [(sp, s, arms) for sp in enc.SPL for s in (0, 1, 2)
            if not os.path.exists(f'{enc.OUT}/runs/{sp}_s{s}.json')]
    t0 = time.time()
    with mp.get_context('fork').Pool(8) as pool:
        for sp, s, t in pool.imap_unordered(enc.job, todo):
            print(f'{sp} seed {s} done in {t:.0f}s (wall {time.time() - t0:.0f}s)', flush=True)
    print('all done', round(time.time() - t0))
