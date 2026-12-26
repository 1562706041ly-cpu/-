"""k4 diagnostic (register_k4.md): same condition 100 % -> 100 %, 4 known + 2 unknown classes.
Record roles = build_ss.py (per installation, record rank % 3: 0 source, 1 / 2 target; fold b swaps T_adapt / T_eval).
Unknown pairs: 3 combinations drawn with default_rng([20261226, i]) from the 5 faults (healthy always known), no repeat.
Labels: 40 per known class (= ss control C2 / C3), spread over installations, windows chosen by
default_rng([LABEL_SEED, installation index]) (as build_ss.py). Output: idx/k4_<K>_fold<f>.npz (index layout of build_mt)."""
import hashlib, json, sys
import numpy as np
sys.path.insert(0, '/projects/sandbox/data-cs75-v1/tools')
import common_cs_v1 as C
import make_splits_cs_v1 as MS
P = dict(np.load('/projects/sandbox/data-cs-mt/pool_mt.npz'))
dom, inst, cls = P['domain'], P['installation'], P['class_name']
role = np.full(len(dom), -1)
for i in C.INSTALLATIONS:
    sel = np.where((dom == '100') & (inst == i))[0]
    recs = sorted(set(P['record'][sel].tolist()))
    if len(recs) >= 3:
        role[sel] = [recs.index(r) % 3 for r in P['record'][sel]]
    else:
        cols = sorted(set(P['column'][sel].tolist()))
        role[sel] = [cols.index(c) % 3 for c in P['column'][sel]]
FAULTS = [c for c in C.CLASSES if c != 'healthy']
combos, seen, i = {}, set(), 0
while len(combos) < 3:
    u = tuple(sorted(np.random.default_rng([20261226, i]).choice(FAULTS, 2, replace=False).tolist(), key=FAULTS.index)); i += 1
    if u in seen: continue
    seen.add(u); combos[f'K{len(combos)}'] = dict(known=['healthy'] + [f for f in FAULTS if f not in u], unknown=list(u))
summ = {}
for name, cfg in combos.items():
    used = cfg['known'] + cfg['unknown']
    ins = [i for c in used for i in C.CLASSES[c]]
    src = np.concatenate([np.where((dom == '100') & (inst == i) & (role == 0))[0] for i in ins])
    tgt = np.concatenate([np.where((dom == '100') & (inst == i) & (role > 0))[0] for i in ins])
    y_src = np.array([used.index(c) for c in cls[src]]); y_tgt = np.array([used.index(c) for c in cls[tgt]])
    per = 40                                   # = labelled windows per known class in the 2-known ss control (C2, C3)
    lab = np.zeros(len(src), bool)
    for c in cfg['known']:
        its = C.CLASSES[c]; base, extra = divmod(per, len(its))
        for j, i in enumerate(its):
            k = base + (1 if j < extra else 0)
            pos = np.where(inst[src] == i)[0]
            perm = np.random.default_rng([C.LABEL_SEED, C.INSTALLATIONS.index(i)]).permutation(len(pos))
            lab[pos[np.sort(perm[:k])]] = True
    for fold in 'ab':
        r = role[tgt]
        part = (np.where(r == 1, 0, 1) if fold == 'a' else np.where(r == 1, 1, 0)).astype(np.int8)
        out = f'/projects/sandbox/k4/idx/k4_{name}_fold{fold}.npz'
        np.savez(out, src=src, tgt=tgt, y_src=y_src, lab_src=lab, y_tgt=y_tgt, part_tgt=part, meta_src=MS.meta(P, src),
                 meta_tgt=MS.meta(P, tgt), class_names=np.array(used, dtype='U12'), known_labels=np.arange(4),
                 unknown_labels=np.array([4, 5]), source_domain=np.array('100'), target_domain=np.array('100'))
        summ[f'{name}_fold{fold}'] = dict(known=cfg['known'], unknown=cfg['unknown'], n_src=len(src), n_lab=int(lab.sum()),
                                          adapt=int((part == 0).sum()), eval=int((part == 1).sum()))
        print(name, fold, summ[f'{name}_fold{fold}'])
json.dump(summ, open('/projects/sandbox/k4/splits_k4.json', 'w'), indent=1, ensure_ascii=False)
