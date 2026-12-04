"""POST-HOC diagnostic (not in v3.1; written after seeing summary_enc_cs_v1.md).
Arm A's clustering + matching applied directly to the v3.1 input (log + per-domain standardisation of A and R),
without the encoder: separates the effect of the preprocessing from the effect of stage-1 training.
'zt' = normalize(x - domain mean) (domain means are 0 by construction), 'ns' = raw standardized x."""
import json
import numpy as np
import enc

out = {}
for sp in enc.SPL:
    d = enc.load_split(sp)
    for K in (5, 7):
        for ds in (True, False):
            r = []
            for seed in (0, 1, 2):
                st, diag = enc.recluster(d['Xs'], d['Xa'], d, K, seed, ds, False, None)
                ev = enc.infer_A(st, d['Xe'], d, K)
                r.append(dict(eval=ev, diag=diag))
            out[f'{sp}|K{K}|{"A" if ds else "A_ns"}'] = r
json.dump(out, open(f'{enc.OUT}/posthoc_input_cs_v1.json', 'w'))
for K in (5, 7):
    for tag in ('A', 'A_ns'):
        rs = [x for sp in enc.SPL for x in out[f'{sp}|K{K}|{tag}']]
        ps = [np.mean([x['eval']['H'] for x in out[f'{sp}|K{K}|{tag}']]) for sp in enc.SPL]
        print(f'K{K} input-{tag}: ' + ' '.join(f'{m} {np.mean([x["eval"][m] for x in rs]):.3f}' for m in enc.BL.evaluate.__code__.co_varnames[:0] or
                                               ['H', 'acc_known', 'rec_unknown', 'acc_unknown_clu', 'nmi']) +
              f' | purity {np.mean([x["diag"]["purity"] for x in rs]):.3f} match_correct {np.mean([x["diag"]["match_correct"] for x in rs]):.2f}'
              f' | H per split ' + ' '.join(f'{p:.3f}' for p in ps))
