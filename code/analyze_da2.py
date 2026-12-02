"""A2 / A2.1 analysis (prereg README section 6, A2 sections 8 and 9). Descriptive tables, P1, P2, comparison rows.
Usage (in the delivery folder):
    python analyze_da2.py [--summary summary_da2.csv] [--da1 results_da1/summary_da1.csv]
                          [--invalid invalid_runs_A2_1.csv] [--out analysis_da2.txt] [--json analysis_da2.json]
Inputs: results_da1/summary_da1.csv holds the 36 E0 / E0' runs (sha256 checked, A2 section 0); summary_da2.csv comes from
summarize_da2.py (missing file = only E0 / E0' are analysed). Statistical unit (prereg section 6): per primary split the mean
over seeds (6 split-level values); bootstrap over the 6 splits with replacement, 10000 resamples, numpy default_rng(0),
percentile 95 % interval of the mean difference; 'higher' = number of paired runs (same split and seed) with A > B, out of 18.
Main table = complete case: a split mean uses the valid seeds only (a split without valid seeds is dropped and listed).
Sensitivity = runs listed in invalid_runs_A2_1.csv without a finished result count as H = 0 (and all other metrics 0).
P1 and P2 use the PRIMARY rule of every method (E4 nearest slot, E3 k-means). E4 with the k-means rule is an extra row.
Baselines are descriptive rows only (A2 section 9); nothing here is used to change a method."""
import argparse
import csv
import hashlib
import json
import math
import os
import sys

import numpy as np

DA1_SHA256 = '5429d257f56a0fb41034b2d6657de32ff5d6ce821cfd154a432b7d26b4ac1740'
SPLITS = [('C1', 1), ('C1', 3), ('C2', 1), ('C2', 3), ('C3', 1), ('C3', 3)]
SEEDS = (0, 1, 2)
METRICS = ['H', 'KNO', 'UNK', 'KNO_class_mean', 'known_false_unk', 'unk_cluster_acc', 'NMI']
N_BOOT = 10000
BOOT_SEED = 0
TAG_METHOD = {'E0': 'E0', 'E0p': 'E0p', 'E2': 'E2', 'E3': 'E3', 'E4': 'E4', 'TRAILER': 'TRAILER', 'NCDLR': 'NCDLR', 'OVANET': 'OVANET'}
# (label, method, rule) ; rule None = primary rule
ARMS = {
    'E0': ('E0', None), "E0'": ('E0p', None), 'E2': ('E2', None), 'E3': ('E3', None), 'E4': ('E4', None),
    'E4[kmeans]': ('E4', 'rule_kmeans'), 'E2[nearest]': ('E2', 'rule_nearest_slot'),
    'TRAILER': ('TRAILER', None), 'NCDLR': ('NCDLR', None), 'OVANet': ('OVANET', None),
}
BASELINES = ['TRAILER', 'NCDLR', 'OVANet']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float('nan')


def load_rows(da1_path, summary_path=None, check_sha=True):
    if check_sha:
        s = sha256(da1_path)
        if s != DA1_SHA256:
            raise SystemExit(f'STOP: {da1_path} sha256 {s} is not the A2 file {DA1_SHA256}')
    rows, seen = [], set()
    paths = [da1_path] + ([summary_path] if summary_path and os.path.exists(summary_path) else [])
    for p in paths:
        with open(p, encoding='utf-8') as fh:
            for r in csv.DictReader(fh):
                rule = r.get('rule') or 'ss_kmeans'
                key = (r['tag'], rule)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(dict(tag=r['tag'], method=r['method'], combo=r['combo'], fold=int(r['fold']), seed=int(r['seed']),
                                 rule=rule, primary=int(r.get('primary') or 1), **{m: _f(r.get(m)) for m in METRICS}))
    return rows


def load_invalid(path):
    """Tags listed in invalid_runs_A2_1.csv (any attempt)."""
    if not path or not os.path.exists(path):
        return set()
    with open(path, encoding='utf-8') as fh:
        return {r['tag'] for r in csv.DictReader(fh) if r.get('tag')}


def tag_of(method, combo, fold, seed):
    pre = 'DA1' if method in ('E0', 'E0p') else 'DA2'
    return f'{pre}_{method}_{combo}_f{fold}_seed{seed}'


def arm_table(rows, method, rule, invalid, sensitivity):
    """{(combo, fold, seed): {metric: value}} for one arm. Sensitivity: invalid runs without result -> all metrics 0."""
    out = {}
    for r in rows:
        if r['method'] != method:
            continue
        if (rule is None and not r['primary']) or (rule is not None and r['rule'] != rule):
            continue
        out[(r['combo'], r['fold'], r['seed'])] = {m: r[m] for m in METRICS}
    if sensitivity:
        for c, f in SPLITS:
            for s in SEEDS:
                if (c, f, s) not in out and tag_of(method, c, f, s) in invalid:
                    out[(c, f, s)] = {m: 0.0 for m in METRICS}
    return out


def split_means(tab, metric):
    """6-vector of split-level means over the available seeds (nan = no valid seed; nan metric values are skipped)."""
    v = []
    for c, f in SPLITS:
        xs = [tab[(c, f, s)][metric] for s in SEEDS if (c, f, s) in tab and not math.isnan(tab[(c, f, s)][metric])]
        v.append(float(np.mean(xs)) if xs else float('nan'))
    return np.array(v)


def bootstrap_ci(d, n_boot=N_BOOT, seed=BOOT_SEED):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return float(lo), float(hi)


def compare(ta, tb, metric, n_boot=N_BOOT):
    """A - B on one metric: split-level mean difference, bootstrap CI, paired-run counts."""
    d = split_means(ta, metric) - split_means(tb, metric)
    keep = ~np.isnan(d)
    lo, hi = bootstrap_ci(d, n_boot)
    pairs = [(ta[k][metric], tb[k][metric]) for k in ta if k in tb]
    valid_pairs = [(a, b) for a, b in pairs if not (math.isnan(a) or math.isnan(b))]
    return dict(metric=metric, mean_diff=float(d[keep].mean()) if keep.any() else float('nan'), ci_lo=lo, ci_hi=hi,
                higher=int(sum(a > b for a, b in valid_pairs)), n_pairs=len(valid_pairs), n_pairs_nan=len(pairs) - len(valid_pairs),
                n_splits=int(keep.sum()), dropped_splits=[f'{c}_fold{f}' for (c, f), k in zip(SPLITS, keep) if not k],
                split_diffs=[None if math.isnan(x) else float(x) for x in d])


def p1(tabs, n_boot=N_BOOT):
    """P1: E4 - E0', H: mean > 0, >= 12 of 18 higher, CI lower bound > -0.01."""
    c = compare(tabs['E4'], tabs["E0'"], 'H', n_boot)
    cond = dict(mean_gt_0=c['mean_diff'] > 0, higher_ge_12=c['higher'] >= 12, ci_lo_gt_m001=c['ci_lo'] > -0.01)
    return dict(comparison=c, conditions=cond, passed=bool(all(cond.values())))


def p2(tabs, n_boot=N_BOOT):
    """P2: E4 - E3: unknown clustering accuracy mean diff > 0 and >= 12 of 18 higher, and the H difference CI lower > -0.02."""
    ca = compare(tabs['E4'], tabs['E3'], 'unk_cluster_acc', n_boot)
    ch = compare(tabs['E4'], tabs['E3'], 'H', n_boot)
    cond = dict(acc_mean_gt_0=ca['mean_diff'] > 0, acc_higher_ge_12=ca['higher'] >= 12, dH_ci_lo_gt_m002=ch['ci_lo'] > -0.02)
    return dict(comparison_acc=ca, comparison_H=ch, conditions=cond, passed=bool(all(cond.values())))


def complete(tab):
    return len(tab) == len(SPLITS) * len(SEEDS)


def analyse(rows, invalid, sensitivity=False, n_boot=N_BOOT):
    tabs = {lab: arm_table(rows, m, r, invalid, sensitivity) for lab, (m, r) in ARMS.items()}
    present = {lab: t for lab, t in tabs.items() if t}
    out = dict(mode='sensitivity_invalid_as_0' if sensitivity else 'complete_case',
               n_runs={lab: len(t) for lab, t in tabs.items()}, descriptive={}, fold_descriptive={}, comparisons=[])
    for lab, t in present.items():
        out['descriptive'][lab] = {m: float(np.nanmean(split_means(t, m))) if not np.all(np.isnan(split_means(t, m))) else float('nan')
                                   for m in METRICS}
        out['fold_descriptive'][lab] = {f'fold{fo}': float(np.nanmean([split_means(t, 'H')[i] for i, (c, f) in enumerate(SPLITS) if f == fo]))
                                        for fo in (1, 3)}
    pairs = [("E0'", 'E0'), ('E4', "E0'"), ('E4', 'E3'), ('E4[kmeans]', "E0'"), ('E4[kmeans]', 'E3'), ('E3', "E0'"), ('E2', "E0'")]
    pairs += [('E4', b) for b in BASELINES] + [(b, "E0'") for b in BASELINES]
    for a, b in pairs:
        if a in present and b in present:
            for m in METRICS:
                out['comparisons'].append(dict(a=a, b=b, **compare(present[a], present[b], m, n_boot)))
    if 'E4' in present and "E0'" in present:
        out['P1'] = p1(present, n_boot)
        out['P1']['complete_18_runs'] = complete(present['E4']) and complete(present["E0'"])
    if 'E4' in present and 'E3' in present:
        out['P2'] = p2(present, n_boot)
        out['P2']['complete_18_runs'] = complete(present['E4']) and complete(present['E3'])
    return out


def _fmt(x, nd=3):
    return 'nan' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:+.{nd}f}'


def report(res):
    L = [f'=== {res["mode"]} ===', 'runs per arm: ' + ', '.join(f'{k}={v}' for k, v in res['n_runs'].items() if v)]
    L.append('split-level means (mean over 6 splits of the per-split seed means):')
    L.append('  arm          ' + ' '.join(f'{m:>15s}' for m in METRICS))
    for lab, d in res['descriptive'].items():
        L.append(f'  {lab:12s} ' + ' '.join(f'{d[m]:15.3f}' for m in METRICS))
    L.append('H by fold (descriptive): ' + '; '.join(f'{lab} fold1 {d["fold1"]:.3f} fold3 {d["fold3"]:.3f}' for lab, d in res['fold_descriptive'].items()))
    L.append('comparisons A - B (mean diff, bootstrap 95 % CI over splits, paired runs with A > B):')
    for c in res['comparisons']:
        extra = f' dropped={c["dropped_splits"]}' if c['dropped_splits'] else ''
        extra += f' nan_pairs={c["n_pairs_nan"]}' if c['n_pairs_nan'] else ''
        L.append(f'  {c["a"]:11s} - {c["b"]:8s} {c["metric"]:15s} {_fmt(c["mean_diff"])} [{_fmt(c["ci_lo"])}, {_fmt(c["ci_hi"])}] '
                 f'higher {c["higher"]}/{c["n_pairs"]}{extra}')
    for k in ('P1', 'P2'):
        if k in res:
            p = res[k]
            L.append(f'{k}: {"PASS" if p["passed"] else "NOT PASSED"}  conditions={p["conditions"]}'
                     + ('' if p['complete_18_runs'] else '  (WARNING: fewer than 18 runs in an arm)'))
        else:
            L.append(f'{k}: not evaluated (arm missing)')
    return '\n'.join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument('--summary', default='summary_da2.csv')
    ap.add_argument('--da1', default=os.path.join(here, 'results_da1', 'summary_da1.csv'))
    ap.add_argument('--invalid', default='invalid_runs_A2_1.csv')
    ap.add_argument('--out', default='analysis_da2.txt')
    ap.add_argument('--json', default='analysis_da2.json')
    ap.add_argument('--n-boot', type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    rows = load_rows(a.da1, a.summary)
    invalid = load_invalid(a.invalid)
    res = dict(inputs=dict(da1=a.da1, da1_sha256=sha256(a.da1), summary=a.summary if os.path.exists(a.summary) else None,
                           invalid=a.invalid if os.path.exists(a.invalid) else None, invalid_tags=sorted(invalid),
                           n_boot=a.n_boot, boot_seed=BOOT_SEED),
               complete_case=analyse(rows, invalid, False, a.n_boot), sensitivity=analyse(rows, invalid, True, a.n_boot))
    text = report(res['complete_case']) + '\n\n' + report(res['sensitivity']) + '\n'
    text += f'\ninvalid runs listed: {len(invalid)}' + (f' ({", ".join(sorted(invalid))})' if invalid else '') + '\n'
    with open(a.out, 'w', encoding='utf-8') as fh:
        fh.write(text)
    with open(a.json, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=1)
    print(text)
    print(f'-> {a.out}, {a.json}')
    return res


if __name__ == '__main__':
    main(sys.argv[1:])
