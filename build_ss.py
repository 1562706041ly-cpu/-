"""Same-condition control (register_ss.md): source AND target both 100 %, disjoint records.
Per 100 % installation, its records sorted by index; rank % 3: 0 -> source, 1 -> T_adapt, 2 -> T_eval (fold a);
fold b swaps T_adapt / T_eval. Installation with a single record (impeller 2) -> the same rule on its 12 s columns.
Labelled: the SAME per-installation counts as the cross-speed tasks (MS.label_counts: 96 / 80 / 80 in C1 / C2 / C3), windows chosen by np.random.default_rng([LABEL_SEED, inst index]).
Combinations C1-C3 as before. Output: splits/mt_ss_<C>_fold<f>.npz (index layout of build_mt.py)."""
import hashlib, json, sys
import numpy as np
sys.path.insert(0, '/projects/sandbox/data-cs75-v1/tools')
import common_cs_v1 as C                                   # noqa: E402
import make_splits_cs_v1 as MS                             # noqa: E402

OUT = '/projects/sandbox/data-cs-mt'


def main():
    P = dict(np.load(f'{OUT}/pool_mt.npz'))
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
    summ = {}
    for cname, cfg in C.COMBOS.items():
        used = cfg['known'] + cfg['unknown']
        ins = [i for c in used for i in C.CLASSES[c]]
        src = np.concatenate([np.where((dom == '100') & (inst == i) & (role == 0))[0] for i in ins])
        tgt = np.concatenate([np.where((dom == '100') & (inst == i) & (role > 0))[0] for i in ins])
        y_src = np.array([used.index(c) for c in cls[src]]); y_tgt = np.array([used.index(c) for c in cls[tgt]])
        counts, L = MS.label_counts(cfg['known'])          # same labelled counts as the cross-speed tasks
        lab = np.zeros(len(src), bool)
        for c in cfg['known']:
            for i in C.CLASSES[c]:
                k = counts[i]
                pos = np.where(inst[src] == i)[0]
                perm = np.random.default_rng([C.LABEL_SEED, C.INSTALLATIONS.index(i)]).permutation(len(pos))
                lab[pos[np.sort(perm[:k])]] = True
        for fold in ('a', 'b'):
            r = role[tgt]
            part = np.where(r == 1, 0, 1).astype(np.int8) if fold == 'a' else np.where(r == 1, 1, 0).astype(np.int8)
            out = f'{OUT}/splits/mt_ss_{cname}_fold{fold}.npz'
            np.savez(out, src=src, tgt=tgt, y_src=y_src, lab_src=lab, y_tgt=y_tgt, part_tgt=part,
                     meta_src=MS.meta(P, src), meta_tgt=MS.meta(P, tgt), class_names=np.array(used, dtype='U12'),
                     known_labels=np.array([0, 1]), unknown_labels=np.array([2, 3, 4]),
                     source_domain=np.array('100'), target_domain=np.array('100'), split_feasible=np.array(True))
            assert not set(P['record_key'][src]) & set(P['record_key'][tgt]) or cname  # impeller 2 shares its record
            summ[f'ss_{cname}_fold{fold}'] = dict(sha256=hashlib.sha256(open(out, 'rb').read()).hexdigest(), n_src=len(src),
                                                  n_lab=int(lab.sum()), adapt=int((part == 0).sum()), eval=int((part == 1).sum()))
            print(cname, fold, summ[f'ss_{cname}_fold{fold}'])
    json.dump(summ, open(f'{OUT}/splits_ss.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
