"""Build the window pool of both domains (100 % source, 50 % target) from the raw column cache.

Input : raw_cache/manifest_raw_cache_cs_v1.json and raw_cache/<dom>/<installation>/col_XXX.npy (valid columns)
Output: <out>/pool_cs_v1.npz and <out>/pool_cs_v1.json

Rules (no random numbers):
  * valid columns: the exclusion rule is recomputed from the cache rms values in the manifest and must agree with
    the valid flags (a column is excluded if, in any of the 4 channels, |rms / folder median - 1| > 0.20).
  * record = column // 5 (one 60 s measurement; an incomplete last group is its own record).
  * 160 windows per (domain, installation).  K valid columns in ascending order; column j gets
    n_j = floor((j + 1) * 160 / K) - floor(j * 160 / K) windows; inside a column with n windows the segment length
    is S = 240000 / n and window i starts at floor(i * S + (S - 2048) / 2) (centred in its segment, non-overlapping
    because n <= 117).
  * X[k] = cache[start:start + 2048, :].T  -> (4, 2048) float32, channels 1, 2, 4, 5, raw amplitude in g.
Order: domain (100, 50) x installation (fixed order of common_cs_v1.INSTALLATIONS) x column x start.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_cs_v1 import (CHANNELS, CLASS_OF, COL_LEN, COLS_PER_RECORD, DOMAINS, FS, INSTALLATIONS, N_PER_INST,  # noqa
                          ROOT, WIN, assert_allowed_path, col_file, dump_json, exclusion, load_json, severity,
                          sha256_file, EXCL_TOL)

MANIFEST = os.path.join(ROOT, 'raw_cache', 'manifest_raw_cache_cs_v1.json')


def valid_columns(entry):
    rms = np.array([c['rms'] for c in entry['columns']], np.float64)
    valid, _, _ = exclusion(rms)
    flags = np.array([c['valid'] for c in entry['columns']])
    if not (valid == flags).all():
        raise SystemExit(f"{entry['domain']}|{entry['installation']}: exclusion flags differ from the rule")
    return [int(c) for c in np.where(valid)[0]]


def placement(cols, n_total=N_PER_INST):
    K = len(cols)
    out = []
    for j, c in enumerate(cols):
        n = (j + 1) * n_total // K - j * n_total // K
        if n * WIN > COL_LEN:
            raise SystemExit('too many windows per column')
        S = COL_LEN / n
        for i in range(n):
            out.append((c, int(np.floor(i * S + (S - WIN) / 2))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=ROOT)
    a = ap.parse_args()
    man = load_json(MANIFEST)
    X, meta = [], []
    info = {}
    for dom in DOMAINS:
        for inst in INSTALLATIONS:
            e = man['entries'][f'{dom}|{inst}']
            cols = valid_columns(e)
            pl = placement(cols)
            cache = {}
            for c, s in pl:
                if c not in cache:
                    p = col_file(dom, inst, c, True)
                    assert_allowed_path(p)
                    cache[c] = np.load(p)
                X.append(cache[c][s:s + WIN, :].T)
                meta.append((dom, inst, CLASS_OF[inst], severity(inst), c, c // COLS_PER_RECORD, s))
            recs = sorted({c // COLS_PER_RECORD for c in cols})
            info[f'{dom}|{inst}'] = dict(
                n_columns=e['n_columns'], excluded_columns=[c['column'] for c in e['columns'] if not c['valid']],
                valid_columns=cols, records=recs, n_records=len(recs),
                windows_per_record={str(r): sum(1 for c, _ in pl if c // COLS_PER_RECORD == r) for r in recs},
                windows_per_column={str(c): sum(1 for cc, _ in pl if cc == c) for c in cols},
                n_windows=len(pl))
    X = np.ascontiguousarray(np.stack(X).astype(np.float32))
    dom, inst, cls, sev, col, rec, st = (np.array(v) for v in zip(*meta))
    reckey = np.array([f'{d}|{i}|r{r}' for d, i, r in zip(dom, inst, rec)])
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, 'pool_cs75_v1.npz')
    np.savez(out, X=X, domain=dom.astype('U3'), installation=inst.astype('U16'), class_name=cls.astype('U12'),
             severity=sev.astype(np.int64), column=col.astype(np.int64), record=rec.astype(np.int64),
             record_key=reckey.astype('U32'), start=st.astype(np.int64), channels=np.array(CHANNELS, np.int64),
             sample_rate_hz=np.int64(FS), window_size=np.int64(WIN))
    sha = sha256_file(out)
    dump_json(dict(file='pool_cs75_v1.npz', sha256=sha, shape=list(X.shape), dtype='float32', channels=list(CHANNELS),
                   domains=dict(source='100', target='75'), per_installation=N_PER_INST,
                   installations=INSTALLATIONS, exclusion_tol=EXCL_TOL, raw_cache_manifest_sha256=sha256_file(MANIFEST),
                   per_domain_installation=info), os.path.join(a.out, 'pool_cs75_v1.json'))
    print(f'{out}: {X.shape} sha256 {sha}')


if __name__ == '__main__':
    main()
