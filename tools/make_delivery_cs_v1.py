"""Write float16 delivery copies of every output file larger than 95 MB and split them into parts < 45 MB.

For each big file F.npz: delivery/F_f16.npz has the same keys; X, X_src, X_tgt are cast to float16 (all other
arrays unchanged).  It is cut into parts of PART bytes: delivery/parts/F_f16.npz.partNN.  The full f16 file is
then deleted (only parts are kept).  delivery/parts_sha256_cs_v1.json lists every part and the merged file with
sha256; delivery/merge_cs_v1.py merges and checks.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_cs_v1 import ROOT, dump_json, sha256_file  # noqa

LIMIT = 95 * 1000 * 1000
PART = 40 * 1024 * 1024                 # 41,943,040 bytes < 45 MB
XKEYS = ('X', 'X_src', 'X_tgt')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=ROOT)
    a = ap.parse_args()
    files = ['pool_cs_v1.npz'] + [f'splits/cs_{c}_fold{f}.npz' for c in ('C1', 'C2', 'C3') for f in ('a', 'b')]
    dd = os.path.join(a.root, 'delivery')
    pd = os.path.join(dd, 'parts')
    os.makedirs(pd, exist_ok=True)
    man = dict(part_bytes=PART, note='float16 copies of the float32 originals; X arrays cast with astype(float16)',
               files={})
    for rel in files:
        src = os.path.join(a.root, rel)
        if os.path.getsize(src) <= LIMIT:
            continue
        D = dict(np.load(src))
        err = 0.0
        for k in XKEYS:
            if k in D:
                h = D[k].astype(np.float16)
                err = max(err, float(np.abs(h.astype(np.float32) - D[k]).max()))
                D[k] = h
        name = os.path.basename(rel)[:-4] + '_f16.npz'
        full = os.path.join(dd, name)
        np.savez(full, **D)
        sha_full, size = sha256_file(full), os.path.getsize(full)
        parts = []
        with open(full, 'rb') as f:
            k = 0
            while True:
                b = f.read(PART)
                if not b:
                    break
                p = os.path.join(pd, f'{name}.part{k:02d}')
                with open(p, 'wb') as g:
                    g.write(b)
                parts.append(dict(file=f'parts/{name}.part{k:02d}', bytes=len(b), sha256=sha256_file(p)))
                k += 1
        os.remove(full)
        man['files'][name] = dict(original=rel, original_sha256=sha256_file(src), merged_sha256=sha_full,
                                  merged_bytes=size, max_abs_float16_error_g=err, parts=parts)
        print(f'{name}: {size} bytes, {len(parts)} parts, max |f16 - f32| = {err:.3g} g', flush=True)
    dump_json(man, os.path.join(dd, 'parts_sha256_cs_v1.json'))


if __name__ == '__main__':
    main()
