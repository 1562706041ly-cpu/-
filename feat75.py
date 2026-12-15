"""confirm-75 step 3: speed and features for the 75 % records with the frozen feat-cs-v1 code (speed.py, features.py,
read-only imports). Only constants that depend on the domain are set for '75' (setting 0.75; the overview rpm and the
overall-RMS threshold are diagnostics only). 100 % features are copied unchanged from features_cs_v1.npz (the 100 %
pool windows are identical, checked). Output: features_cs75_v1.npz in the pool order of data-cs75-v1."""
import json, os, re, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/feat-cs-v1')
import common as CM                                            # noqa: E402
import speed as SP                                             # noqa: E402
import features as FT                                          # noqa: E402

OUT = '/projects/sandbox/feat-cs75-v1'
CACHE75 = '/projects/sandbox/data-cs75-v1/raw_cache/75'
POOL = '/projects/sandbox/data-cs75-v1/pool_cs75_v1.npz'


def allowed(path):
    p = os.path.abspath(path)
    if 'raw-bruinsma' in p or 'raw_cache_excluded' in p or '/raw_cache/50' in p:
        raise RuntimeError('forbidden path: ' + p)
    return p


for M in (CM, SP, FT):
    M.assert_allowed = allowed
    M.SETTING = dict(CM.SETTING, **{'75': 0.75})
    M.OVERVIEW_RPM = dict(CM.OVERVIEW_RPM, **{'75': 0.75 * 1480.0})
SP.OVERALL_THR = dict(SP.OVERALL_THR, **{'75': 0.0})


def records75():
    out = {}
    for inst in sorted(os.listdir(CACHE75)):
        for fn in sorted(os.listdir(os.path.join(CACHE75, inst))):
            m = re.match(r'col_(\d+)\.npy$', fn)
            if m:
                out.setdefault(f'75|{inst}|r{int(m.group(1)) // 5}', []).append(os.path.join(CACHE75, inst, fn))
    return out


def speed_one(args):
    key, cols = args
    f_sync = 2 * CM.MAINS * 0.75 / CM.POLES
    blocks = []
    for c in cols:
        x = CM.np.load(allowed(c)).astype(np.float64)[:, 0]
        for b in range(len(x) // SP.BLOCK):
            blocks.append(SP.bruinsma(x[b * SP.BLOCK:(b + 1) * SP.BLOCK], f_sync))
    fr = float(np.median(blocks))
    sp_cols = [c for c in cols]
    SP.load_col = lambda p: np.load(allowed(p)).astype(np.float64)
    fs_est, prom, _ = SP.estimate_fs(sp_cols, fr, CM.MAINS * 0.75)
    return key, dict(f_r=fr, rpm=fr * 60, f_s=float(CM.MAINS * 0.75) if prom < 3 else fs_est, f_s_prominence=prom,
                     block_iqr_hz=float(np.subtract(*np.percentile(blocks, [75, 25]))), n_blocks=len(blocks))


def work(args):
    FT.load_col = lambda p: np.load(allowed(p)).astype(np.float64)
    return FT._work(args)


def main():
    import multiprocessing as mp
    t0 = time.time()
    recs = records75()
    with mp.Pool(8) as p:
        sp = dict(p.map(speed_one, sorted(recs.items())))
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(records=sp), open(f'{OUT}/speed_cs75_v1.json', 'w'), indent=1)
    rpm = np.array([v['rpm'] for v in sp.values()])
    print('75 % rpm min / median / max', rpm.min().round(2), np.median(rpm).round(2), rpm.max().round(2), flush=True)
    jobs = [(k, recs[k], sp[k]['f_r'], sp[k]['f_s']) for k in sorted(recs)]
    with mp.Pool(8) as p:
        res = {k: o for k, o, _, _, _ in p.imap_unordered(work, jobs)}
    z = np.load(POOL)
    X, rk, dom = z['X'], z['record_key'], z['domain']
    table = FT.feature_table()
    old = np.load('/projects/sandbox/feat-cs-v1/features_cs_v1.npz')
    assert list(old['names']) == [r['name'] for r in table]
    F = np.zeros((len(X), len(table)))
    m100 = dom == '100'
    o100 = old['domain'] == '100'
    assert np.array_equal(old['record_key'][o100], rk[m100])
    F[m100] = old['F'][o100]
    i75 = np.where(dom == '75')[0]
    sf = {}
    for i in range(0, len(i75), 512):
        for k, v in FT.short_features(X[i75[i:i + 512]]).items():
            sf.setdefault(k, []).append(v)
    sf = {k: np.concatenate(v, 0) for k, v in sf.items()}
    for j, r in enumerate(table):
        if r['unit'] == 'S':
            F[i75, j] = sf[r['item']][:, FT.CH.index(r['channel'])]
        else:
            F[i75, j] = [res[k][r['name']] for k in rk[i75]]
    np.savez_compressed(f'{OUT}/features_cs75_v1.npz', F=F, names=old['names'], domain=dom, record_key=rk,
                        installation=z['installation'], class_name=z['class_name'])
    print('nan/inf', int((~np.isfinite(F)).sum()), 'seconds', round(time.time() - t0))


if __name__ == '__main__':
    main()
