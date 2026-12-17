"""data-cs-mt (register_mt.md): additional transfer tasks on the centrifugal pump, built with the data-cs-v1 rules.

Merged pool = pool_cs_v1 (100 %, 50 %) + the 75 % rows of pool_cs75_v1 (the 100 % rows of both pools are identical,
checked). Merged features likewise (features_cs_v1 + 75 % rows of features_cs75_v1; same 260 names).
Tasks (source -> target): 50to100, 75to100, 50to75, 75to50. For each task and combination C1-C3, fold a / b: exactly
the rules of make_splits_cs_v1.py (labelled windows: LABEL_SEED permutation per source installation; target records
ranked per installation, fold a even rank -> T_adapt). Fallback (registered): a target installation with only ONE record (100 %: impeller 2) is split by alternating its
12 s columns instead of records (weaker separation: same 60 s measurement). Output: index-only split files splits/mt_<task>_<C>_fold<f>.npz
(pool indices, labels, masks, meta) + pool_mt.npz (X, merged) + features_mt.npz.
"""
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, '/projects/sandbox/data-cs75-v1/tools')
import common_cs_v1 as C                                         # noqa: E402  (CLASSES, COMBOS, INSTALLATIONS, LABEL_*)
import make_splits_cs_v1 as MS                                   # noqa: E402  (label_counts, labelled_mask, META_DT)

OUT = '/projects/sandbox/data-cs-mt'
TASKS = {'50to100': ('50', '100'), '75to100': ('75', '100'), '50to75': ('50', '75'), '75to50': ('75', '50')}


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def merged():
    a = dict(np.load('/projects/sandbox/data-cs-v1/pool_cs_v1.npz'))
    b = dict(np.load('/projects/sandbox/data-cs75-v1/pool_cs75_v1.npz'))
    ia, ib = a['domain'] == '100', b['domain'] == '100'
    assert np.array_equal(a['X'][ia], b['X'][ib]) and np.array_equal(a['record_key'][ia], b['record_key'][ib])
    j = b['domain'] == '75'
    P = {k: (np.concatenate([a[k], b[k][j]]) if np.ndim(a[k]) and len(a[k]) == len(a['domain']) else a[k]) for k in a}
    fa = dict(np.load('/projects/sandbox/feat-cs-v1/features_cs_v1.npz'))
    fb = dict(np.load('/projects/sandbox/feat-cs75-v1/features_cs75_v1.npz'))
    assert list(fa['names']) == list(fb['names'])
    assert np.array_equal(fa['record_key'], a['record_key']) and np.array_equal(fb['record_key'], b['record_key'])
    assert np.abs(fa['F'][fa['domain'] == '100'] - fb['F'][fb['domain'] == '100']).max() == 0
    F = np.concatenate([fa['F'], fb['F'][fb['domain'] == '75']])
    return P, F, fa['names']


def main():
    P, F, names = merged()
    np.savez(f'{OUT}/pool_mt.npz', **P)
    np.savez(f'{OUT}/features_mt.npz', F=F, names=names, domain=P['domain'], record_key=P['record_key'])
    dom, inst, cls = P['domain'], P['installation'], P['class_name']
    os.makedirs(f'{OUT}/splits', exist_ok=True)
    summ = {}
    fallback = []
    for task, (S, T) in TASKS.items():
        for cname, cfg in C.COMBOS.items():
            used = cfg['known'] + cfg['unknown']
            insts = [i for c in used for i in C.CLASSES[c]]
            src = np.concatenate([np.where((dom == S) & (inst == i))[0] for i in insts])
            tgt = np.concatenate([np.where((dom == T) & (inst == i))[0] for i in insts])
            y_src = np.array([used.index(c) for c in cls[src]], np.int64)
            y_tgt = np.array([used.index(c) for c in cls[tgt]], np.int64)
            counts, L = MS.label_counts(cfg['known'])
            assert all((inst[src] == i).sum() == 160 for i in counts)
            lab = MS.labelled_mask({i: src[inst[src] == i] for i in counts}, counts)
            lab_src = np.array([lab.get(int(i), False) for i in src])
            assert int(lab_src.sum()) == L
            rank = np.zeros(len(tgt), np.int64)
            nrec = {}
            for i in insts:
                sel = np.where(inst[tgt] == i)[0]
                recs = sorted(set(P['record'][tgt[sel]].tolist()))
                nrec[i] = len(recs)
                if len(recs) >= 2:
                    rank[sel] = [recs.index(r) for r in P['record'][tgt[sel]]]
                else:                      # registered fallback: a single 60 s record -> alternate its 12 s columns
                    cols = sorted(set(P['column'][tgt[sel]].tolist()))
                    rank[sel] = [cols.index(c) for c in P['column'][tgt[sel]]]
                    fallback.append(f'{task}:{i}')
            feas = all(n >= 2 for n in nrec.values())
            for fold in C.FOLDS:
                part = (rank % 2).astype(np.int8) if fold == 'a' else (1 - rank % 2).astype(np.int8)
                out = f'{OUT}/splits/mt_{task}_{cname}_fold{fold}.npz'
                np.savez(out, src=src, tgt=tgt, y_src=y_src, lab_src=lab_src, y_tgt=y_tgt, part_tgt=part,
                         meta_src=MS.meta(P, src), meta_tgt=MS.meta(P, tgt), class_names=np.array(used, dtype='U12'),
                         known_labels=np.array([0, 1]), unknown_labels=np.array([2, 3, 4]),
                         source_domain=np.array(S), target_domain=np.array(T), split_feasible=np.array(feas))
                summ[f'{task}_{cname}_fold{fold}'] = dict(sha256=sha(out), n_src=len(src), n_lab=L, n_tgt=len(tgt),
                                                          adapt=int((part == 0).sum()), eval=int((part == 1).sum()),
                                                          feasible=feas, min_records=min(nrec.values()),
                                                          column_fallback=sorted(set(fallback)))
                print(task, cname, fold, summ[f'{task}_{cname}_fold{fold}'], flush=True)
    json.dump(dict(pool_sha256=sha(f'{OUT}/pool_mt.npz'), features_sha256=sha(f'{OUT}/features_mt.npz'), splits=summ),
              open(f'{OUT}/splits_mt.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
