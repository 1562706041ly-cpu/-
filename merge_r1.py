"""Merge ab_gearm / ab_hust parts into <out> and check sha256 of all 4 packages (ab_pump / ab_motor must already be
in <out> from the ab run). Usage: python merge_r1.py <folder with *.part* (recursive)> <out>"""
import glob, hashlib, json, os, sys
SHA = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_sha256_r1.json')))
src, out = sys.argv[1], sys.argv[2]
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
for name in ('ab_gearm.npz', 'ab_hust.npz'):
    parts = sorted(glob.glob(os.path.join(src, '**', name + '.part*'), recursive=True))
    if not parts: sys.exit(f'STOP: no parts of {name} under {src}')
    with open(os.path.join(out, name), 'wb') as f:
        for p in parts: f.write(open(p, 'rb').read())
for name, s in SHA.items():
    p = os.path.join(out, name)
    if not os.path.exists(p): sys.exit(f'STOP: {p} missing')
    if sha(p) != s: sys.exit(f'STOP: {name} sha256 differs')
    print(name, 'sha256 OK', flush=True)
