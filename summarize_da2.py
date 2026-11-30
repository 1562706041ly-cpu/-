"""Collect the finished DA1_* (E0, E0') and DA2_* (E2, E3, E4, TRAILER, NCDLR, OVANET) runs into one CSV.
Usage (in the delivery folder): python summarize_da2.py [--root runs_paderborn] [--out summary_da2.csv]
One row per (run, rule). The primary rule of a method has primary=1 (E4, TRAILER, NCDLR: rule_nearest_slot; E2, E3, OVANET:
rule_kmeans; E0, E0': ss_kmeans of the unchanged script). The secondary rule of E2, E4, TRAILER, NCDLR (A2.1 section 5)
is written as an extra row with primary=0. Columns follow summarize_da1.py (KNO = known_acc over windows, KNO_class_mean =
known_recall_mean, unk_cluster_acc = M2 'new', NMI) plus 'rule' and 'primary'. Metrics are read, never judged."""
import argparse
import csv
import glob
import json
import os
import re

COLS = ['tag', 'method', 'combo', 'fold', 'seed', 'rule', 'primary', 'n_eval', 'n_unlabeled', 'KNO', 'UNK', 'H',
        'KNO_class_mean', 'known_false_unk', 'unk_cluster_acc', 'NMI']
TAG1 = re.compile(r'DA1_(E0p?)_(C\d)_f(\d)_seed(\d+)$')
TAG2 = re.compile(r'DA2_(E2|E3|E4|TRAILER|NCDLR|OVANET)_(C\d)_f(\d)_seed(\d+)$')


def row(tag, method, combo, fold, seed, rule, primary, v, op, m2):
    return dict(tag=tag, method=method, combo=combo, fold=fold, seed=seed, rule=rule, primary=int(primary),
                n_eval=v['n_val'], n_unlabeled=v['n_unlabeled'], KNO=op['known_acc'], UNK=op['unk_recall'], H=op['H'],
                KNO_class_mean=op.get('known_recall_mean'), known_false_unk=op['known_false_unk'],
                unk_cluster_acc=m2['new'], NMI=m2['nmi'])


def collect(root):
    rows = []
    for f in sorted(glob.glob(os.path.join(root, 'DA[12]_*', 'results_exp2.json'))):
        tag = os.path.basename(os.path.dirname(f))
        m1, m2t = TAG1.match(tag), TAG2.match(tag)
        if not (m1 or m2t):
            continue
        m = m1 or m2t
        method, combo, fold = m.group(1), m.group(2), int(m.group(3))
        with open(f, encoding='utf-8') as fh:
            r = json.load(fh)
        for key, v in r.items():
            seed = int(key.split('seed')[1])
            da = v.get('da_v2')
            if m1 or da is None:
                rows.append(row(tag, method, combo, fold, seed, 'ss_kmeans', True, v, v['openset']['V'], v['M2_GCD+半监督KMeans']['V']))
                continue
            main = da['main_rule']
            rows.append(row(tag, method, combo, fold, seed, main, True, v, v['openset']['V'], v['M2_GCD+半监督KMeans']['V']))
            sec = da.get('secondary_rule')
            if sec and sec in da:
                rows.append(row(tag, method, combo, fold, seed, sec, False, v, da[sec]['openset'], da[sec]['M2']))
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='runs_paderborn')
    ap.add_argument('--out', default='summary_da2.csv')
    a = ap.parse_args()
    rows = collect(a.root)
    with open(a.out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, COLS)
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} rows ({len({r["tag"] for r in rows})} runs) -> {a.out}')
    for meth in ('E0', 'E0p', 'E2', 'E3', 'E4', 'TRAILER', 'NCDLR', 'OVANET'):
        hs = [r['H'] for r in rows if r['method'] == meth and r['primary']]
        if hs:
            print(f'{meth:8s} runs={len(hs):2d} mean H (primary rule) = {sum(hs) / len(hs):.4f}')
