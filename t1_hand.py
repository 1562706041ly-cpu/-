"""T1 (hand features X3, descriptive, dev data): 5-NN accuracy of true unknown classes on T_adapt,
(a) all neighbours, (b) neighbours from other records only. Also share of nearest neighbours in the same record."""
import sys, json, numpy as np
sys.path[:0] = ['/projects/sandbox/m1', '/projects/sandbox/ac-dev', '/projects/sandbox/mcc5', '/projects/sandbox/motor', '/projects/sandbox/hust']
import run_m1 as M
from common_ac import v33
from sklearn.neighbors import NearestNeighbors

def records(unit):
    if unit.startswith('100to'):
        t, sp = unit.split('_', 1)
        p = f'/projects/sandbox/data-cs-v1/splits/cs_{sp}.npz' if t == '100to50' else f'/projects/sandbox/data-cs75-v1/splits/cs75_{sp}.npz'
        s = np.load(p, allow_pickle=True); return np.asarray(s['meta_tgt']['record'])[np.asarray(s['part_tgt']) == 0]
    if unit.startswith('mcc5H_'):
        import data_mcc5 as D; b = D.build(unit.split('_')[1], 1000)
    elif unit.startswith('2000to'):
        import data_motor as D; D.UNSEALED['ok'] = True; t, sp = unit.split('_'); b = D.build(sp, int(t[6:]))
    elif unit.startswith('g3000to'):
        import data_m as D; D.UNSEALED['ok'] = True; t, sp = unit.split('_'); b = D.build(sp, int(t[7:]))
    else:
        import data_hust as D; D.UNSEALED['ok'] = True; t, sp = unit.split('_'); b = D.build(sp, int(t[5:]))
    return b['meta']['record'][b['ti'][b['part'] == 0]]

out = {}
for u in M.units():
    d = M.load(u); _, Sa, _ = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    rec = records(u); assert len(rec) == len(Sa), u
    m = ~np.isin(d['ya'], d['known']); X, y, r = Sa[m], d['ya'][m], rec[m]
    nb = NearestNeighbors(n_neighbors=60).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    acc_all = np.mean([np.mean(y[n[:5]] == y[i]) for i, n in enumerate(nb)])
    same1 = np.mean([r[n[0]] == r[i] for i, n in enumerate(nb)])
    accx = []
    for i, n in enumerate(nb):
        o = [j for j in n if r[j] != r[i]][:5]
        if len(o) == 5: accx.append(np.mean(y[o] == y[i]))
    out[u] = dict(acc_all=acc_all, acc_other_record=float(np.mean(accx)) if accx else float('nan'), cover=len(accx) / len(nb), nn1_same_record=same1)
DS = {'pump': '100to', 'motor': '2000to', 'gearM': 'g3000to', 'hust': 'h40to', 'gearH': 'mcc5H'}
for k, p in DS.items():
    v = [o for uu, o in out.items() if uu.startswith(p)]
    print(k, ' '.join(f"{m} {np.nanmean([o[m] for o in v]):.3f}" for m in ('acc_all', 'acc_other_record', 'cover', 'nn1_same_record')))
json.dump(out, open('/projects/sandbox/m1/t1_hand.json', 'w'), default=float)
