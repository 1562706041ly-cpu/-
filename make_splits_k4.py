"""k4: build the 6 diagnostic split files locally (CPU, numpy only).
Inputs: the 3 parts of pool_mt_f16.npz (data branch) and the index splits in ./idx (computed in the sandbox with
data-cs-mt/build_mt.py). Output: <out>/mt_<task>_<C>_fold<f>_f16.npz (cs_adapter layout) + data_sha256_k4.json.
Usage: python make_splits_k4.py <folder with pool_mt_f16.npz.part*> <output folder>"""
import glob, hashlib, io, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
POOL_SHA = open(os.path.join(HERE, 'pool_mt_f16.sha256')).read().split()[0]
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def main():
    src, out = sys.argv[1], sys.argv[2]
    parts = sorted(glob.glob(os.path.join(src, '**', 'pool_mt_f16.npz.part*'), recursive=True))
    assert len(parts) == 3, f'expected 3 parts, found {parts}'
    buf = b''.join(open(p, 'rb').read() for p in parts)
    if hashlib.sha256(buf).hexdigest() != POOL_SHA:
        sys.exit('STOP: merged pool sha256 differs (incomplete download?)')
    print('pool sha256 OK', flush=True)
    P = np.load(io.BytesIO(buf))
    X = P['X']
    os.makedirs(out, exist_ok=True)
    shas = {}
    for f in sorted(glob.glob(os.path.join(HERE, 'idx', 'k4_*.npz'))):
        s = np.load(f)
        name = os.path.basename(f)[:-4] + '_f16.npz'
        p = os.path.join(out, name)
        np.savez(p, X_src=X[s['src']], y_src=s['y_src'], lab_src=s['lab_src'], meta_src=s['meta_src'], X_tgt=X[s['tgt']],
                 y_tgt=s['y_tgt'], part_tgt=s['part_tgt'], meta_tgt=s['meta_tgt'], class_names=s['class_names'],
                 known_labels=s['known_labels'], unknown_labels=s['unknown_labels'], source_domain=s['source_domain'],
                 target_domain=s['target_domain'])
        assert len(s['known_labels']) == 4
        shas[name] = sha(p)
        print(name, flush=True)
    json.dump(dict(note='written by make_splits_k4.py', files=shas), open(os.path.join(out, 'data_sha256_k4.json'), 'w'), indent=1)
    print('done ->', out)
if __name__ == '__main__':
    main()
