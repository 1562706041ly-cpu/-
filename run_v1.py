"""python run_v1.py --data D:/ab/data --out <dir> [--units u1,u2] [--seeds 0,1,2] [--check reference_v1.npz]
Stage 1 predicts every run and saves predictions; stage 2 then loads target labels and evaluates."""
import argparse, json, os, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_frozen as AF, v1_data as D, v1_predict as V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--units', default=None); ap.add_argument('--seeds', default='0,1,2'); ap.add_argument('--check', default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    units = a.units.split(',') if a.units else [u for f in D.FILES.values() for u in D.list_units(a.data, f)]
    seeds = [int(s) for s in a.seeds.split(',')]
    P = {}
    for u in units:
        d = D.load_inputs(a.data, u)
        for s in seeds:
            r = V.predict(d, s)
            P[f'{u}|s{s}|final'], P[f'{u}|s{s}|pa'], P[f'{u}|s{s}|n_unk'] = r['final'], r['pa'], np.int64(r['n_unk'])
        print('predicted', u, flush=True)
    np.savez_compressed(os.path.join(a.out, 'pred_v1.npz'), **P)
    if a.check:
        with np.load(a.check) as z:
            bad = [f'{u}|s{s}' for u in units for s in seeds if not np.array_equal(P[f'{u}|s{s}|final'], z[f'{u}|s{s}|final'])]
        print(f'reference check: {len(units) * len(seeds) - len(bad)}/{len(units) * len(seeds)} identical', ('differ: ' + ', '.join(bad)) if bad else '')
    R = []
    for u in units:
        y = D.load_eval_labels(a.data, u)
        for s in seeds:
            n = int(P[f'{u}|s{s}|n_unk'])
            m = AF.metrics(P[f'{u}|s{s}|final'], y['ye'], D.KNOWN, D.UNKNOWN, n)
            R.append(dict(unit=u, seed=s, K_hat_u=n, **{k: m[k] for k in ('H', 'acc_known', 'rec_unknown', 'acc_unknown_clu', 'nmi', 'frac_pred_unknown')}))
    json.dump(R, open(os.path.join(a.out, 'eval_v1.json'), 'w'), indent=1, default=float)
    print('wrote', len(R), 'runs')


if __name__ == '__main__':
    main()
