"""noise-cp (register_noise.md): 222-feature recomputation with additive white Gaussian noise on the TARGET domain
(50 %) of the 100 % -> 50 % task. Source (100 %) stays clean.
For every target 12 s column file and channel: noise ~ N(0, P / 10^(SNR/10)), P = mean power of the de-meaned channel in
that column; one generator per (SNR, column path) -> long-segment features and the 2048-point pool windows are computed
from the SAME noisy column (windows = noisy column[start:start + 2048]). Speed estimates (f_r, f_s) are the clean ones
(rotational speed treated as measured, e.g. by a tachometer). Feature code: feat-cs-v1/features.py (imported, unchanged).
Usage: python noise_feat.py <snr_db>  -> features_snr<snr>.npz (same layout as features_cs_v1.npz)
"""
import json, os, sys, time, zlib
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/feat-cs-v1')
import features as FT                                     # noqa: E402
from common import CACHE, POOL, ROOT, record_columns, load_col   # noqa: E402

OUT = '/projects/sandbox/noise-cp'
SNR = float(sys.argv[1]) if __name__ == '__main__' else None


def noisy(path, snr):
    x = load_col(path)
    if '/50/' not in path:
        return x
    rng = np.random.default_rng([int(snr * 10) + 1000, zlib.crc32(path.encode())])
    p = (x - x.mean(0)).var(0)
    return x + rng.standard_normal(x.shape) * np.sqrt(p / 10 ** (snr / 10))


def _work(args):
    key, cols, fr, fs_e, snr = args
    out, bandlog, nseg = FT.record_long_features([noisy(c, snr) for c in cols], fr, fs_e)
    return key, out


def main():
    import multiprocessing as mp
    t0 = time.time()
    sp = json.load(open(f'{ROOT}/speed_cs_v1.json'))['records']
    recs = record_columns()
    jobs = [(k, recs[k], sp[k]['f_r'], sp[k]['f_s'], SNR) for k in sorted(recs)]
    with mp.Pool(6) as pool:
        res = dict(pool.imap_unordered(_work, jobs))
    z = np.load(POOL)
    X = z['X'].copy()
    t = np.where(z['domain'] == '50')[0]
    cache = {}
    for i in t:
        path = os.path.join(CACHE, '50', str(z['installation'][i]), f'col_{int(z["column"][i]):03d}.npy')
        if path not in cache:
            cache = {path: noisy(path, SNR)}
        c = cache[path]
        s = int(z['start'][i])
        X[i] = c[s:s + X.shape[2]].T.astype(np.float32)
    # sanity: clean source windows equal the cache slices
    i0 = int(np.where(z['domain'] == '100')[0][0])
    c0 = load_col(os.path.join(CACHE, '100', str(z['installation'][i0]), f'col_{int(z["column"][i0]):03d}.npy'))
    assert np.allclose(c0[int(z['start'][i0]):int(z['start'][i0]) + X.shape[2]].T, X[i0], atol=1e-6)
    sf = {}
    for i in range(0, len(X), 512):
        for k, v in FT.short_features(X[i:i + 512]).items():
            sf.setdefault(k, []).append(v)
    sf = {k: np.concatenate(v, 0) for k, v in sf.items()}
    table = FT.feature_table()
    F = np.zeros((len(X), len(table)))
    for j, r in enumerate(table):
        F[:, j] = sf[r['item']][:, FT.CH.index(r['channel'])] if r['unit'] == 'S' else \
            np.array([res[k][r['name']] for k in z['record_key']])
    assert np.isfinite(F).all()
    np.savez_compressed(f'{OUT}/features_snr{SNR:g}.npz', F=F, names=np.array([r['name'] for r in table]),
                        domain=z['domain'], record_key=z['record_key'])
    print('done snr', SNR, round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
