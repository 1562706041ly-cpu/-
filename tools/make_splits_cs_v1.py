"""Materialise the 6 cross-condition splits cs_{C1,C2,C3}_fold{a,b}.npz from pool_cs_v1.npz.

Source (100 %): all windows of the 5 classes of the combination; 10 % of the known-class source windows labelled.
  Labelled count: L = round(0.10 * number of known-class source windows); each of the 2 known classes gets L / 2;
  inside a class the L / 2 are spread over its installations as evenly as possible (the first L/2 mod n_inst
  installations in fixed order get one more).  Which windows: for every source installation a fixed permutation
  np.random.default_rng([LABEL_SEED, installation index]).permutation(160) of its pool windows (pool order); the
  first k are labelled.  The permutation does not depend on the combination, so labelled sets are nested.
Target (50 %): all windows of the 5 classes, all unlabelled.  Per target installation the records (column // 5)
  remaining after exclusion are sorted by index; fold a: even rank -> T_adapt (0), odd rank -> T_eval (1);
  fold b: swapped.  Feasible iff every target installation has >= 2 records.
Labels: 0 healthy, 1 known fault, 2..4 unknown classes in the order of COMBOS.
y_src holds the true class id of every source window; only windows with lab_src == True may use it in training.
Also writes splits/split_assignment_cs_v1.tsv and splits/splits_cs_v1.json.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_cs_v1 import (CLASSES, COMBOS, FOLDS, INSTALLATIONS, LABEL_FRACTION, LABEL_SEED, ROOT, SOURCE, TARGET,  # noqa
                          dump_json, load_json, sha256_file)

META_DT = [('pool_index', 'i8'), ('installation', 'U16'), ('class_name', 'U12'), ('severity', 'i8'),
           ('record', 'U32'), ('column', 'i8'), ('start', 'i8')]


def label_counts(known):
    n_known = sum(160 * len(CLASSES[c]) for c in known)
    L = int(round(LABEL_FRACTION * n_known))
    per_class = L // len(known)
    assert per_class * len(known) == L
    out = {}
    for c in known:
        insts = CLASSES[c]
        base, extra = divmod(per_class, len(insts))
        for j, i in enumerate(insts):
            out[i] = base + (1 if j < extra else 0)
    return out, L


def labelled_mask(idx_by_inst, counts):
    """idx_by_inst: inst -> pool indices (pool order) of its source windows"""
    lab = {}
    for inst, k in counts.items():
        idx = idx_by_inst[inst]
        perm = np.random.default_rng([LABEL_SEED, INSTALLATIONS.index(inst)]).permutation(len(idx))
        lab.update({int(i): True for i in idx[np.sort(perm[:k])]})
    return lab


def meta(P, idx):
    m = np.zeros(len(idx), META_DT)
    m['pool_index'] = idx
    for f, src in (('installation', 'installation'), ('class_name', 'class_name'), ('severity', 'severity'),
                   ('record', 'record_key'), ('column', 'column'), ('start', 'start')):
        m[f] = P[src][idx]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', default=os.path.join(ROOT, 'pool_cs75_v1.npz'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'splits'))
    a = ap.parse_args()
    pman = load_json(a.pool[:-4] + '.json')
    sha = sha256_file(a.pool)
    if sha != pman['sha256']:
        raise SystemExit(f'pool sha256 mismatch {sha}')
    P = dict(np.load(a.pool))
    dom, inst, cls = P['domain'], P['installation'], P['class_name']
    os.makedirs(a.out, exist_ok=True)
    tsv, summary = [], {}
    for cname, cfg in COMBOS.items():
        used = cfg['known'] + cfg['unknown']
        insts = [i for c in used for i in CLASSES[c]]
        src = np.concatenate([np.where((dom == SOURCE) & (inst == i))[0] for i in insts])
        tgt = np.concatenate([np.where((dom == TARGET) & (inst == i))[0] for i in insts])
        y_src = np.array([used.index(c) for c in cls[src]], np.int64)
        y_tgt = np.array([used.index(c) for c in cls[tgt]], np.int64)
        counts, L = label_counts(cfg['known'])
        lab = labelled_mask({i: src[inst[src] == i] for i in counts}, counts)
        lab_src = np.array([lab.get(int(i), False) for i in src])
        assert int(lab_src.sum()) == L
        # target record rank per installation
        rank = np.zeros(len(tgt), np.int64)
        nrec = {}
        for i in insts:
            sel = np.where(inst[tgt] == i)[0]
            recs = sorted(set(P['record'][tgt[sel]].tolist()))
            nrec[i] = len(recs)
            rank[sel] = [recs.index(r) for r in P['record'][tgt[sel]]]
        feasible = all(n >= 2 for n in nrec.values())
        for fold in FOLDS:
            part = (rank % 2).astype(np.int8) if fold == 'a' else (1 - rank % 2).astype(np.int8)
            out = os.path.join(a.out, f'cs75_{cname}_fold{fold}.npz')
            np.savez(out, X_src=P['X'][src], y_src=y_src, lab_src=lab_src, meta_src=meta(P, src),
                     X_tgt=P['X'][tgt], y_tgt=y_tgt, part_tgt=part, meta_tgt=meta(P, tgt),
                     class_names=np.array(used, dtype='U12'), known_labels=np.array([0, 1], np.int64),
                     unknown_labels=np.array([2, 3, 4], np.int64),
                     label_map=np.array([f'{k}:{c}:{"known" if k < 2 else "unknown"}' for k, c in enumerate(used)],
                                        dtype='U32'),
                     source_domain=np.array(SOURCE), target_domain=np.array(TARGET), combo=np.array(cname),
                     fold=np.array(fold), split_feasible=np.array(feasible), channels=P['channels'],
                     sample_rate_hz=P['sample_rate_hz'], window_size=P['window_size'],
                     pool_sha256=np.array(sha), label_seed=np.int64(LABEL_SEED))
            s = dict(file=os.path.basename(out), sha256=sha256_file(out), bytes=os.path.getsize(out),
                     feasible=feasible, n_src=len(src), n_lab=int(lab_src.sum()), n_tgt=len(tgt),
                     labelled_per_installation=counts, target_records_per_installation=nrec, per_class={})
            for k, c in enumerate(used):
                ms, mt = y_src == k, y_tgt == k
                s['per_class'][c] = dict(
                    label=k, src_windows=int(ms.sum()), src_labelled=int((ms & lab_src).sum()),
                    adapt_windows=int((mt & (part == 0)).sum()), eval_windows=int((mt & (part == 1)).sum()),
                    adapt_records=len(set(P['record_key'][tgt[mt & (part == 0)]].tolist())),
                    eval_records=len(set(P['record_key'][tgt[mt & (part == 1)]].tolist())))
            summary[f'{cname}_fold{fold}'] = s
            for j, i in enumerate(tgt):
                tsv.append(f'{cname}_fold{fold}\t{int(i)}\t{P["record_key"][i]}\t{"adapt" if part[j] == 0 else "eval"}')
            print(f"{out}: src {len(src)} (lab {int(lab_src.sum())}) tgt {len(tgt)} adapt/eval "
                  f"{int((part == 0).sum())}/{int((part == 1).sum())} feasible={feasible}", flush=True)
    tsv_path = os.path.join(a.out, 'split_assignment_cs75_v1.tsv')
    with open(tsv_path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('split\tpool_index\trecord\tside\n' + '\n'.join(tsv) + '\n')
    dump_json(dict(pool_sha256=sha, label_seed=LABEL_SEED, assignment_tsv_sha256=sha256_file(tsv_path),
                   splits=summary), os.path.join(a.out, 'splits_cs75_v1.json'))
    print(f'assignment sha256 {sha256_file(tsv_path)}')


if __name__ == '__main__':
    main()
