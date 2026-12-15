"""Merge the float16 parts of the 6 split files (100 % -> 75 %) and check every sha256.
  python merge_cmp75.py --dest D:\\DCWRU_Data\\cmp75\\splits_f16"""
import argparse, hashlib, json, os
here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument('--dest', required=True); a = ap.parse_args()
os.makedirs(a.dest, exist_ok=True)
man = json.load(open(os.path.join(here, 'parts_sha256_cmp75.json')))
def sha(p):
    x = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            x.update(b)
    return x.hexdigest()
ok = True
for n, v in man['parts'].items():
    if sha(os.path.join(here, 'parts', n)) != v:
        print('FAIL part', n); ok = False
for f, v in man['merged'].items():
    if not ok:
        break
    out = os.path.join(a.dest, f)
    with open(out, 'wb') as g:
        for n in sorted(p for p in man['parts'] if p.startswith(f + '.part')):
            g.write(open(os.path.join(here, 'parts', n), 'rb').read())
    r = sha(out) == v
    print(('OK ' if r else 'FAIL ') + f)
    ok &= r
print('RESULT: ALL OK' if ok else 'RESULT: FAILED')
