"""Evaluate the 54 baseline runs on 100 % -> 75 % and compare with methods v1 / v2 / v3 (register_confirm_75.md sec. 3).

Same evaluator / bootstrap as cmp_v1 (evaluate_cmp.evaluate_final, compare); only split_truth reads the 75 % split files.
Comparisons: v1, v2, v3 minus OVANet, DCC, PLA-CLM on H and acc_unknown_clu, seeds 0-2 paired, split-level bootstrap.
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/cmp-cs-v1/sandbox_tools')
sys.path.insert(0, '/projects/sandbox/v33-cs')
import v33                                          # noqa: E402,F401  (adds feat-cs-v1 to path)
import evaluate_cmp as EV                           # noqa: E402

RUNS = '/projects/sandbox/.work/rc75/x/runs_cmp75'
MAN = '/projects/sandbox/.work/rc75/x/code_manifest_cmp75.json'
DSHA = '/projects/sandbox/cmp75/code/data_sha256_cmp75.json'
M75 = '/projects/sandbox/confirm75/runs'
OUT = '/projects/sandbox/cmp75-eval'
BASE = {'OVANET': 'OVANet', 'DCC': 'DCC', 'PLACLM': 'PLA-CLM'}
SEEDS = (0, 1, 2)


def split_truth75(sp):
    s = np.load(f'/projects/sandbox/data-cs75-v1/splits/cs75_{sp}.npz')
    part = s['part_tgt']
    return (np.asarray(s['y_tgt'])[part == 1], np.asarray(s['meta_tgt']['pool_index'])[part == 1],
            [int(k) for k in s['known_labels']], [int(k) for k in s['unknown_labels']])


def main():
    man = json.load(open(MAN))['files']
    dsha = json.load(open(DSHA))['files']
    checks, res = [], {b: {} for b in BASE}
    for b in BASE:
        for sp in EV.SPL:
            ye, pool, known, unknown = split_truth75(sp)
            for s in SEEDS:
                tag = f'C75_{b}_{sp}_s{s}'
                info = json.load(open(f'{RUNS}/{tag}/run_info.json'))
                z = np.load(f'{RUNS}/{tag}/pred_cmp.npz', allow_pickle=False)
                ok = dict(tag=tag, smoke0=info['smoke_steps'] == 0, seed=info['seed'] == s,
                          code=all(man[f] == h for f, h in info['code_sha256'].items()),
                          data=info['data_sha256'] == dsha[f'cs75_{sp}_f16.npz'],
                          pool=bool(np.array_equal(np.asarray(z['pool_index_eval']), pool)), device=info['device'])
                checks.append(ok)
                assert all(v for k, v in ok.items() if k not in ('tag', 'device')), ok
                ev = EV.evaluate_final(z['final'], ye, known, unknown, int(z['n_unknown_cat']), str(z['clu_status']))
                ev['seconds'] = info['seconds']
                res[b][(sp, s)] = ev
    meth = {m: {} for m in ('v1', 'v2', 'v3')}
    for p in glob.glob(f'{M75}/*.json'):
        d = json.load(open(p))
        if d['seed'] in SEEDS:
            for m in meth:
                meth[m][(d['split'], d['seed'])] = d[m]
    assert all(len(v) == 18 for v in meth.values()) and all(len(v) == 18 for v in res.values())

    def mean(r, k):
        return float(np.nanmean([v[k] for v in r.values()]))
    allr = {**{m: meth[m] for m in meth}, **{BASE[b]: res[b] for b in BASE}}
    desc = {n: {k: mean(r, k) for k in EV.METRICS + ('n_unknown_cat',)} for n, r in allr.items()}
    for n, r in allr.items():
        desc[n]['per_split_H'] = {sp: float(np.mean([r[(sp, s)]['H'] for s in SEEDS])) for sp in EV.SPL}
        desc[n]['n_clu_nan'] = int(sum(not np.isfinite(v['acc_unknown_clu']) for v in r.values()))
    cmp = {}
    for m in meth:
        for b in BASE:
            for k in ('H', 'acc_unknown_clu'):
                cmp[f'{m} - {BASE[b]} | {k}'] = EV.compare(meth[m], res[b], k)
    out = dict(checks_all_ok=True, n_runs=len(checks), devices=sorted(set(c['device'] for c in checks)),
               descriptive_seeds_0_2=desc, comparisons=cmp,
               sha_upload_zip=hashlib.sha256(open('/projects/sandbox/.work/rc75/upload_cmp75.zip', 'rb').read()).hexdigest())
    json.dump(out, open(f'{OUT}/summary_cmp75.json', 'w'), indent=1, ensure_ascii=False)
    L = ['descriptive (seeds 0-2, 18 runs each)', f"{'':9s} acc_k  rec_u  H      cluacc nmi    n_unk"]
    for n, v in desc.items():
        L.append(f"{n:9s} {v['acc_known']:.3f}  {v['rec_unknown']:.3f}  {v['H']:.3f}  {v['acc_unknown_clu']:.3f}  "
                 f"{v['nmi']:.3f}  {v['n_unknown_cat']:.2f}  clu_nan={v['n_clu_nan']}")
    L.append('')
    L.append('per-split H')
    for n, v in desc.items():
        L.append(f"{n:9s} " + ' '.join(f"{sp}:{h:.3f}" for sp, h in v['per_split_H'].items()))
    L.append('')
    L.append('paired comparisons (split-level bootstrap 95 %)')
    for k, c in cmp.items():
        L.append(f"{k:32s} {c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}] {c['verdict']:14s} "
                 f"pairs {c['n_pairs']} (+{c['n_gt']} ={c['n_eq']} -{c['n_lt']})")
    open(f'{OUT}/summary_cmp75.txt', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
