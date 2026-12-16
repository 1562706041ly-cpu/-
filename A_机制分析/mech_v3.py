"""Mechanism analysis of the v3 first-round correction (descriptive only; no method change, no new decision rule).

The round-1 correction of v3 (= v110 'RL-1') is applied to method v1's decision on x~ (round 0), before any training,
so it is recomputed exactly here: method_v1_full(x~) -> v91.sr. Equality with the stored changed_frac is asserted.
T_adapt true labels are used only to describe the correction.
Usage: python mech_v3.py 50|75
"""
import json
import sys

import numpy as np

sys.dont_write_bytecode = True
for p in ('/projects/sandbox/v41r-cs', '/projects/sandbox/v91', '/projects/sandbox/confirm75', '/projects/sandbox/feat-cs-v1'):
    sys.path.insert(0, p)
import v41                                                     # noqa: E402
import v91                                                     # noqa: E402
from v41 import v33                                            # noqa: E402

SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']


def one(sp, seed, dom):
    if dom == '75':
        import run75
        d = run75.load75(sp)
        stored = json.load(open(f'/projects/sandbox/confirm75/runs/{sp}_s{seed}.json'))['v3_rounds'][0]
    else:
        d = v33.load(sp)
        stored = json.load(open(f'/projects/sandbox/v110/runs/{sp}_s{seed}.json'))['RL-1']['rounds'][0]
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    res, _, info = v41.method_v1_full(*X3, d, seed)
    pa = info['pa']
    pa2, _, _, ch = v91.sr(X3, d, res, info, seed)
    assert abs(float(ch.mean()) - stored['changed_frac']) < 1e-12, (sp, seed)
    isk = np.isin(d['ya'], d['known'])
    pk = pa < 100                                   # windows labelled known by v1 (candidates for correction)
    err = pk & ~isk                                 # true-unknown windows inside known pseudo-labels
    return dict(n=len(pa), n_pk=int(pk.sum()), n_err=int(err.sum()), n_ch=int(ch.sum()),
                ch_unk=int((ch & ~isk).sum()), ch_known=int((ch & isk).sum()),
                n_true_known_in_pk=int((pk & isk).sum()))


def main():
    dom = sys.argv[1]
    rows = []
    for sp in SPL:
        for s in range(10):
            r = one(sp, s, dom)
            r.update(split=sp, seed=s)
            rows.append(r)
    S = {k: sum(r[k] for r in rows) for k in ('n', 'n_pk', 'n_err', 'n_ch', 'ch_unk', 'ch_known', 'n_true_known_in_pk')}
    summ = dict(
        domain=dom, runs=len(rows),
        changed_frac=S['n_ch'] / S['n'],
        precision=S['ch_unk'] / S['n_ch'],                         # changed windows that are truly unknown
        base_rate=S['n_err'] / S['n_pk'],                          # truly unknown among v1-known pseudo-labels
        recall=S['ch_unk'] / S['n_err'] if S['n_err'] else float('nan'),   # of these errors, share corrected
        damage=S['ch_known'] / S['n_true_known_in_pk'],            # truly known windows wrongly moved to unknown
        err_before=S['n_err'] / S['n'], err_after=(S['n_err'] - S['ch_unk'] + S['ch_known']) / S['n'],
        per_split={sp: dict(precision=sum(r['ch_unk'] for r in rows if r['split'] == sp)
                            / max(1, sum(r['n_ch'] for r in rows if r['split'] == sp)),
                            base_rate=sum(r['n_err'] for r in rows if r['split'] == sp)
                            / sum(r['n_pk'] for r in rows if r['split'] == sp)) for sp in SPL})
    json.dump(dict(summary=summ, rows=rows), open(f'/projects/sandbox/v3-mech/mech_{dom}.json', 'w'), indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items() if k != 'per_split'}))
    for sp, v in summ['per_split'].items():
        print(sp, round(v['precision'], 3), round(v['base_rate'], 3))


if __name__ == '__main__':
    main()
