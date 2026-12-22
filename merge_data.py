"""Merge the downloaded data parts into ab_pump.npz / ab_motor.npz and check sha256.
Usage: python merge_data.py <folder that contains the *.part* files (searched recursively)> <output folder>"""
import glob, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SHA = json.load(open(os.path.join(HERE, 'data_sha256.json')))
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for name, sha in SHA.items():
    parts = sorted(glob.glob(os.path.join(src, '**', name + '.part*'), recursive=True))
    if not parts:
        sys.exit(f'STOP: no parts of {name} under {src}')
    h = hashlib.sha256()
    with open(os.path.join(out, name), 'wb') as f:
        for p in parts:
            b = open(p, 'rb').read(); h.update(b); f.write(b)
    if h.hexdigest() != sha:
        sys.exit(f'STOP: {name} sha256 differs ({len(parts)} parts found) - download again')
    print(f'{name}: {len(parts)} parts, sha256 OK', flush=True)
print('done ->', out)
