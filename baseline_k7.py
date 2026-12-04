"""feat-cs-v1 no-network baseline (full features, no CORAL) re-run unchanged at K = 5 (reproduction check) and K = 7."""
import os
import sys
import json
sys.path.insert(0, '/projects/sandbox/feat-cs-v1')
import numpy as np
import baseline as BL
from common import SPLITS

out = {}
ref = json.load(open('/projects/sandbox/feat-cs-v1/baseline_cs_v1.json'))['results']
for sp in BL.SPL:
    s = np.load(f'{SPLITS}/cs_{sp}.npz')
    si, ti = s['meta_src']['pool_index'], s['meta_tgt']['pool_index']
    ys, lab, yt, part = s['y_src'], s['lab_src'], s['y_tgt'], s['part_tgt']
    known, unknown = list(s['known_labels']), list(s['unknown_labels'])
    ta, te = ti[part == 0], ti[part == 1]
    ya, ye = yt[part == 0], yt[part == 1]
    Xs, Xa, Xe = BL.prepare(BL.kept, si, ta, te, True)
    for K in (5, 7):
        out[f'{sp}|K{K}'] = [BL.run_one(Xs, ys, lab, Xa, ya, Xe, ye, K, seed, known, unknown) for seed in BL.SEEDS]
    r5 = [r['deploy']['H'] for r in out[f'{sp}|K5']]
    rr = [r['deploy']['H'] for r in ref[sp]['full|none']['runs']['oracleK']]
    assert np.allclose(r5, rr), (sp, r5, rr)
    print(sp, 'K5 reproduced', np.round(r5, 3), 'K7', np.round([r['deploy']['H'] for r in out[f'{sp}|K7']], 3), flush=True)
json.dump(out, open('/projects/sandbox/enc-cs-v1/baseline_nonet_cs_v1.json', 'w'))
