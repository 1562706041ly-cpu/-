"""Extract the used CSVs (explicit file names, 100 % and 50 % only), convert them to the float32 raw column cache,
apply the column exclusion rule, and delete the extracted CSVs.

  raw_cache/<dom>/<installation>/col_XXX.npy           valid columns, (240000, 4) float32, channels 1, 2, 4, 5
  raw_cache_excluded/<dom>/<installation>/col_XXX.npy  columns removed by the exclusion rule (kept only so that the
                                                       verifier can recompute the rule; never used for windows)
  raw_cache/manifest_raw_cache_cs_v1.json              per column: sha256, rms per channel, deviation, valid flag

Usage: python build_raw_cache_cs_v1.py [--only DOM:INST ...] [--tmp DIR]
Never extracts anything under Vibration/Motor-2/75: archive paths are built from DOMAINS = ('100', '50') only and
checked by assert_allowed_path; the extracted file set is compared with the requested set.
"""
import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_cs_v1 import (ARCHIVE, CHANNELS, COL_LEN, DOMAINS, EXTRACTOR, INSTALLATIONS, ROOT, archive_path,  # noqa
                          assert_allowed_path, col_file, cache_dir, column_rms, dump_json, exclusion, load_json,
                          sha256_file, EXCL_TOL)

MANIFEST = os.path.join(ROOT, 'raw_cache', 'manifest_raw_cache_cs_v1.json')


def parse_csv(path):
    with open(path, encoding='ascii') as f:
        hdr = f.readline().rstrip('\r\n').split(',')
    n = len(hdr) - 1
    if hdr[0] != 'time' or hdr[1:] != [str(i) for i in range(n)]:
        raise SystemExit(f'unexpected header in {path}: {hdr[:5]}')
    a = np.loadtxt(path, delimiter=',', skiprows=1, dtype=np.float64)
    if a.shape != (COL_LEN, n + 1):
        raise SystemExit(f'unexpected shape {a.shape} in {path}')
    t = a[:, 0]
    tdev = float(np.abs(t - np.arange(1, COL_LEN + 1) / 20000.0).max())
    v = a[:, 1:].astype(np.float32)
    rt = float(np.abs(v.astype(np.float64) - a[:, 1:]).max())            # float32 round-trip error
    return v, tdev, rt


def do_one(dom, inst, tmp):
    paths = [archive_path(dom, inst, ch) for ch in CHANNELS]
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    cmd = [EXTRACTOR, 'x', '-r-', '-y', '-bd', '-bso0', '-bsp0', f'-o{tmp}', ARCHIVE] + paths
    subprocess.run(cmd, check=True)
    got = sorted(os.path.relpath(os.path.join(dp, f), tmp).replace('\\', '/')
                 for dp, _, fs in os.walk(tmp) for f in fs)
    if got != sorted(paths):
        shutil.rmtree(tmp)
        raise SystemExit(f'extracted set differs from requested: {got}')
    for g in got:
        assert_allowed_path(g)
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(parse_csv, [os.path.join(tmp, p) for p in paths]))
    csv_bytes = {p: os.path.getsize(os.path.join(tmp, p)) for p in paths}
    time_dev = max(r[1] for r in res)
    f32_err = max(r[2] for r in res)
    shutil.rmtree(tmp)                                                      # CSVs deleted right after parsing
    ncol = {r[0].shape[1] for r in res}
    if len(ncol) != 1:
        raise SystemExit(f'{dom}/{inst}: channels have different column counts {ncol}')
    ncol = ncol.pop()
    data = np.stack([r[0] for r in res], axis=-1)                           # (COL_LEN, ncol, 4)
    del res
    cols = [np.ascontiguousarray(data[:, c, :]) for c in range(ncol)]
    del data
    rms = np.array([column_rms(a) for a in cols])
    valid, med, dev = exclusion(rms)
    entries = []
    for c, a in enumerate(cols):
        p = col_file(dom, inst, c, bool(valid[c]))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.save(p, a)
        entries.append(dict(column=c, valid=bool(valid[c]), file=os.path.relpath(p, ROOT), sha256=sha256_file(p),
                            rms=[round(float(x), 6) for x in rms[c]], rel_dev=[round(float(x), 4) for x in dev[c]]))
    print(f'{dom:>3} {inst:<15} cols {ncol:3d} excluded {[c for c in range(ncol) if not valid[c]]}', flush=True)
    return dict(domain=dom, installation=inst, n_columns=ncol, archive_paths=paths, csv_bytes=csv_bytes,
                time_column_max_dev_s=time_dev, float32_roundtrip_max_err=f32_err, median_rms=[round(float(x), 6) for x in med], n_excluded=int((~valid).sum()), columns=entries)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', default=None, help='DOM:INST items, e.g. 50:"soft foot 1"')
    ap.add_argument('--tmp', default=os.path.join(ROOT, '_tmp_csv'))
    ap.add_argument('--manifest', default=MANIFEST)
    a = ap.parse_args()
    assert_allowed_path(a.tmp)
    jobs = [(d, i) for d in DOMAINS for i in INSTALLATIONS]
    if a.only:
        want = {tuple(x.split(':', 1)) for x in a.only}
        jobs = [j for j in jobs if j in want]
    man = load_json(a.manifest) if os.path.exists(a.manifest) else dict(entries={})
    man.update(channels=list(CHANNELS), dtype='float32', column_shape=[COL_LEN, len(CHANNELS)],
               exclusion_rule=f'column excluded if |rms/median - 1| > {EXCL_TOL} in any used channel; rms after '
                              'mean removal, computed in float64 from the float32 cache; median over all columns '
                              'of the same folder (installation, domain)')
    for dom, inst in jobs:
        for old in (cache_dir(dom, inst, True), cache_dir(dom, inst, False)):
            if os.path.exists(old):
                shutil.rmtree(old)
        man['entries'][f'{dom}|{inst}'] = do_one(dom, inst, a.tmp)
        os.makedirs(os.path.dirname(a.manifest), exist_ok=True)
        man['entries'] = {k: man['entries'][k] for k in sorted(man['entries'])}
        dump_json(man, a.manifest)
    if os.path.exists(a.tmp):
        shutil.rmtree(a.tmp)


if __name__ == '__main__':
    main()
