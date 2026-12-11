"""Merge the pool parts and check every sha256.  python merge_pu_v1.py --dest D:\\DCWRU_Data\\pu_v1"""
import argparse, hashlib, json, shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--dest', required=True)
a = ap.parse_args()
here = Path(__file__).resolve().parent
dest = Path(a.dest)
dest.mkdir(parents=True, exist_ok=True)
man = json.loads((here / 'parts_sha256_pu_v1.json').read_text())


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


ok = True
for name, hv in man['parts'].items():
    if sha(here / 'parts' / name) != hv:
        print('FAIL part', name); ok = False
if ok:
    with open(dest / 'pool_pu_f16.npy', 'wb') as out:
        for name in sorted(man['parts']):
            with open(here / 'parts' / name, 'rb') as f:
                shutil.copyfileobj(f, out)
    for f in ('pool_index.npy', 'splits_pu_v1.npz'):
        shutil.copy(here / f, dest / f)
    for f, hv in man['merged'].items():
        r = sha(dest / f) == hv
        print('OK' if r else 'FAIL', f)
        ok &= r
print('RESULT: ALL OK' if ok else 'RESULT: FAILED')
