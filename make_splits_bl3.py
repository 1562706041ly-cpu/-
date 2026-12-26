"""bl3: build the 36 baseline split files (cs_adapter layout) from the ab packages the methods used
(ab_gearm.npz, ab_motor.npz, ab_hust.npz: same source rows, labelled mask, T_adapt / T_eval rows and labels as v1 / v2).
Windows: the raw float16 windows of the package (baselines apply their own per-window z-score). X_tgt = [T_adapt; T_eval],
part_tgt = 0 / 1. pool_index = row of the package pool (used to check T_eval order in the sandbox evaluator).
Content check: sha256 of every split's arrays against content_sha256_bl3.json (sandbox build).
Usage: python make_splits_bl3.py <folder with ab_*.npz> <output folder> [--write-ref]"""
import hashlib, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
DOM = {'g3000to1000': ('3000', '1000'), 'g3000to2000': ('3000', '2000'), '2000to1000': ('2000', '1000'),
       '2000to3000': ('2000', '3000'), 'h40to20': ('40', '20'), 'h40to70': ('40', '70')}
PKG = {'gearm': 'ab_gearm.npz', 'motor': 'ab_motor.npz', 'hust': 'ab_hust.npz'}


def meta(pool_rows, y):
    m = np.zeros(len(pool_rows), dtype=[('pool_index', 'i8'), ('installation', 'U16'), ('class_name', 'U12'), ('severity', 'i8'),
                                        ('record', 'U32'), ('column', 'i8'), ('start', 'i8')])
    m['pool_index'] = pool_rows; m['installation'] = 'na'; m['class_name'] = [f'c{int(v)}' for v in y]; m['record'] = 'na'
    return m


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    ref_p = os.path.join(HERE, 'content_sha256_bl3.json')
    ref = {} if '--write-ref' in sys.argv else json.load(open(ref_p))
    got = {}
    for ds, fn in PKG.items():
        Z = np.load(os.path.join(src, fn))
        W = Z['W']
        for u in [str(x) for x in Z['units']]:
            g = lambda k: Z[f'{u}|{k}']
            s, a, e = g('s'), g('a'), g('e')
            sd, td = DOM[u.split('_')[0]]
            D = dict(X_src=W[s], y_src=g('ys').astype(np.int64), lab_src=g('lab').astype(bool), meta_src=meta(s, g('ys')),
                     X_tgt=np.concatenate([W[a], W[e]]), y_tgt=np.concatenate([g('ya'), g('ye')]).astype(np.int64),
                     part_tgt=np.concatenate([np.zeros(len(a)), np.ones(len(e))]).astype(np.int8),
                     meta_tgt=meta(np.concatenate([a, e]), np.concatenate([g('ya'), g('ye')])),
                     class_names=np.array(['k0', 'k1', 'u2', 'u3', 'u4']), known_labels=np.array([0, 1]),
                     unknown_labels=np.array([2, 3, 4]), source_domain=np.array(sd), target_domain=np.array(td))
            h = hashlib.sha256()
            for k in ('X_src', 'y_src', 'lab_src', 'X_tgt', 'y_tgt', 'part_tgt'):
                h.update(np.ascontiguousarray(D[k]).tobytes())
            got[u] = h.hexdigest()
            if ref and ref.get(u) != got[u]:
                sys.exit(f'STOP: content of {u} differs from the sandbox build')
            np.savez(os.path.join(out, f'bl3_{u}_f16.npz'), **D)
            print(u, D['X_src'].shape, D['X_tgt'].shape, flush=True)
    if '--write-ref' in sys.argv:
        json.dump(got, open(ref_p, 'w'), indent=1)
    print('done', len(got), 'splits ->', out)


if __name__ == '__main__':
    main()
