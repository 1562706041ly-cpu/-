"""confirm-75 step 2: raw column cache for the 75 % domain from the sealed CSVs (sha256-verified), same parsing,
float32 cast and exclusion rule as data-cs-v1/tools/build_raw_cache_cs_v1.py. The 100 % manifest entries are copied
unchanged from data-cs-v1. Writes raw_cache/manifest_raw_cache_cs_v1.json of this package."""
import hashlib, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_cs_v1 import (CHANNELS, INSTALLATIONS, ROOT, ROOT100, col_file, column_rms, dump_json, exclusion,  # noqa
                          load_json, sha256_file, EXCL_TOL, COL_LEN)
import parse75 as BR

SEALED = '/projects/sandbox/raw-bruinsma/sealed_75'
MAN_SEALED = '/projects/sandbox/raw-bruinsma/sealed_75_manifest.sha256'


def main():
    sha = {l.split('  ', 1)[1].strip(): l.split('  ', 1)[0] for l in open(MAN_SEALED)}
    old = load_json(os.path.join(ROOT100, 'raw_cache', 'manifest_raw_cache_cs_v1.json'))
    man = dict(old); man['entries'] = {k: v for k, v in old['entries'].items() if k.startswith('100|')}
    for inst in INSTALLATIONS:
        rel = [f'./Vibration/Motor-2/75/{inst}/Vibration_Motor-2_75_time-{inst}-ch{ch}.csv' for ch in CHANNELS]
        for r in rel:
            p = os.path.join(SEALED, r[2:])
            h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
            if h != sha[r]:
                raise SystemExit(f'sha256 mismatch {r}')
        with ProcessPoolExecutor(4) as ex:
            res = list(ex.map(BR.parse_csv, [os.path.join(SEALED, r[2:]) for r in rel]))
        ncol = {x[0].shape[1] for x in res}
        assert len(ncol) == 1
        ncol = ncol.pop()
        data = np.stack([x[0] for x in res], axis=-1)
        cols = [np.ascontiguousarray(data[:, c, :]) for c in range(ncol)]
        rms = np.array([column_rms(a) for a in cols])
        valid, med, dev = exclusion(rms)
        entries = []
        for c, a in enumerate(cols):
            p = col_file('75', inst, c, bool(valid[c]))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.save(p, a)
            entries.append(dict(column=c, valid=bool(valid[c]), file=os.path.relpath(p, ROOT), sha256=sha256_file(p),
                                rms=[round(float(x), 6) for x in rms[c]], rel_dev=[round(float(x), 4) for x in dev[c]]))
        man['entries'][f'75|{inst}'] = dict(domain='75', installation=inst, n_columns=ncol, source_files=rel,
                                            time_column_max_dev_s=max(x[1] for x in res),
                                            float32_roundtrip_max_err=max(x[2] for x in res),
                                            median_rms=[round(float(x), 6) for x in med], n_excluded=int((~valid).sum()),
                                            columns=entries)
        print(f'75 {inst:<15} cols {ncol:3d} excluded {[c for c in range(ncol) if not valid[c]]}', flush=True)
    os.makedirs(os.path.join(ROOT, 'raw_cache'), exist_ok=True)
    man['entries'] = {k: man['entries'][k] for k in sorted(man['entries'])}
    dump_json(man, os.path.join(ROOT, 'raw_cache', 'manifest_raw_cache_cs_v1.json'))


if __name__ == '__main__':
    main()
