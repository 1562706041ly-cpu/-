"""Manifest, prediction, and independent evaluation for the second-stage audit."""
import argparse
import hashlib
from pathlib import Path
import platform
import traceback

import numpy as np
import scipy
import sklearn
import torch

from run_v1_audit import load_json, make_manifest, metrics, save_csv, save_json, sha
import v1_data as D
import v1_stage2 as S

ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTICS = ('H', 'acc_known', 'rec_unknown', 'frac_pred_unknown', 'acc_unknown_clu',
               'nmi', 'K_hat_u', 'K_error', 'known_distance', 'unknown_distance')
CONTRASTS = (('S1', 'S0'), ('S2', 'S1'), ('S3', 'S0'))


def environment():
    return dict(platform=platform.platform(), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                torch=torch.__version__)


def manifest(data, smoke):
    stage1 = make_manifest(data, smoke)
    stage1['methods'] = list(S.METHODS)
    return stage1


def verify_freeze(data):
    frozen = load_json(ROOT / 'v1_stage2_freeze.json')
    if frozen['environment'] != environment():
        raise ValueError('The execution environment differs from the frozen environment')
    for name, expected in frozen['sha256'].items():
        content = (ROOT / name).read_bytes().replace(b'\r\n', b'\n')
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f'Frozen file changed: {name}')
    expected_manifest = load_json(ROOT / 'v1_stage2_manifest.json')
    if manifest(data, False) != expected_manifest:
        raise ValueError('Run list or dataset SHA256 differs from the frozen manifest')
    return expected_manifest


def b0_reference(args, run, existing):
    unit, seed = run['unit'], run['seed']
    if args.smoke:
        with np.load(args.reference, allow_pickle=False) as ref:
            return ref[f'{unit}|s{seed}|final']
    ref = existing[(unit, seed)]
    path = args.reference / 'predictions' / ref['prediction']
    if sha(path) != ref['prediction_sha256']:
        raise ValueError('Stage 1 reference prediction changed')
    return np.load(path, allow_pickle=False)


def predict(args, frozen_manifest):
    if not args.smoke:
        frozen = load_json(ROOT / 'v1_stage2_freeze.json')
        if sha(args.reference / 'prediction_records.json') != frozen['stage1_reference_index_sha256']:
            raise ValueError('The stage 1 prediction index differs from the frozen reference')
    paths = args.out / 'predictions'
    paths.mkdir(parents=True, exist_ok=False)
    records, failures = [], []
    existing = {} if args.smoke else {
        (r['unit'], r['seed']): r for r in load_json(args.reference / 'prediction_records.json')
        if r['method'] == 'B0'
    }
    for index, run in enumerate(frozen_manifest['runs'], 1):
        print(f'predict {index}/{len(frozen_manifest["runs"])} {run["unit"]} seed={run["seed"]}', flush=True)
        accesses = []
        try:
            raw = D.load_inputs(args.data, run['unit'], standardize=False, on_read=accesses.append)
            standard = D.load_inputs(args.data, run['unit'], on_read=accesses.append)
            if accesses != ['s', 'a', 'e', 'ys', 'lab'] * 2:
                raise AssertionError('Unexpected prediction members')
            result = S.predict(raw, standard, run['seed'])
            expected = b0_reference(args, run, existing)
            if not np.array_equal(result['S0']['final'], expected):
                raise AssertionError('S0 differs from frozen v1 reference')
            if set(result) != set(S.METHODS):
                raise AssertionError('Prediction arms differ from the manifest')
        except Exception as error:
            traceback.print_exc()
            result = {arm: dict(error=f'{type(error).__name__}: {error}') for arm in S.METHODS}
        for arm, record in result.items():
            context = dict(**run, method=arm, members_read=accesses,
                           input_sha256=frozen_manifest['inputs'][run['dataset']])
            if 'error' in record:
                failures.append(dict(**context, **record))
                print(f'incomplete {run["unit"]} seed={run["seed"]} {arm}: {record["error"]}', flush=True)
                continue
            filename = f'{index:03d}-{arm}.npz'
            path = paths / filename
            final = record.pop('final')
            distances = record.pop('eval_distance')
            np.savez_compressed(path, final=final, eval_distance=distances)
            records.append(dict(**context, **record, prediction=filename, prediction_sha256=sha(path),
                                n_source=len(raw['Xs']), n_source_labeled=int(raw['lab'].sum()),
                                n_adapt=len(raw['Xa']), n_eval=len(raw['Xe'])))
    save_json(args.out / 'prediction_records.json', records)
    save_json(args.out / 'prediction_failures.json', failures)
    print(f'prediction stage complete: {len(records)} saved, {len(failures)} incomplete', flush=True)
    if args.smoke and failures:
        raise RuntimeError('Smoke prediction failed')


def contrast_summary(rows, frozen_manifest):
    by_key = {(r['dataset'], r['unit'], r['seed'], r['method']): r for r in rows}
    devices = sorted({r['dataset'] for r in frozen_manifest['runs']})
    summaries = []
    for device in devices:
        unit_rows = [r for r in rows if r['dataset'] == device]
        groups = {'all': unit_rows, **{direction: [r for r in unit_rows if r['unit'].split('_')[0] == direction]
                                      for direction in sorted({r['unit'].split('_')[0] for r in unit_rows})}}
        for direction, group in groups.items():
            for method, reference in CONTRASTS:
                pairs = [(r, by_key[(device, r['unit'], r['seed'], reference)]) for r in group
                         if r['method'] == method and (device, r['unit'], r['seed'], reference) in by_key]
                item = dict(dataset=device, direction=direction, method=method, reference=reference,
                            paired_runs=len(pairs), paired_units=len({r['unit'] for r, _ in pairs}))
                for metric in DIAGNOSTICS:
                    by_unit = {}
                    for row, other in pairs:
                        if row[metric] is not None and other[metric] is not None:
                            by_unit.setdefault(row['unit'], []).append(row[metric] - other[metric])
                    unit_deltas = [np.mean(values) for values in by_unit.values()]
                    item[f'{metric}_delta'] = float(np.mean(unit_deltas)) if unit_deltas else None
                    item[f'{metric}_unit_sd'] = float(np.std(unit_deltas, ddof=1)) if len(unit_deltas) > 1 else None
                    item[f'{metric}_n_units'] = len(unit_deltas)
                summaries.append(item)
    return summaries


def arm_summary(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['dataset'], row['method']), []).append(row)
    result = []
    for (device, method), records in sorted(groups.items()):
        summary = dict(dataset=device, method=method, completed=len(records))
        if method == 'S3':
            summary['fallback_n'] = sum(r['weighted_audit']['fallback'] is not None for r in records)
        for name in DIAGNOSTICS:
            vals = [r[name] for r in records if r[name] is not None]
            summary[name] = float(np.mean(vals)) if vals else None
        result.append(summary)
    return result


def evaluate(args, frozen_manifest):
    records = load_json(args.out / 'prediction_records.json')
    failures = load_json(args.out / 'prediction_failures.json')
    expected = {(r['unit'], r['seed'], arm) for r in frozen_manifest['runs'] for arm in S.METHODS}
    accounted = [(r['unit'], r['seed'], r['method']) for r in records + failures]
    if set(accounted) != expected or len(accounted) != len(expected):
        raise ValueError('Prediction pass is missing registered outcomes')
    for row in records:
        if sha(args.out / 'predictions' / row['prediction']) != row['prediction_sha256']:
            raise ValueError('A sealed prediction changed')
    rows, labels = [], {}
    for row in records:
        try:
            unit = row['unit']
            if unit not in labels:
                labels[unit] = D.load_eval_labels(args.data, unit)['ye']
            ye = labels[unit]
            with np.load(args.out / 'predictions' / row['prediction'], allow_pickle=False) as arrays:
                final, distances = arrays['final'], arrays['eval_distance']
            if not (final.shape == distances.shape == ye.shape) or not np.isfinite(distances).all():
                raise ValueError('Unexpected evaluation array')
            result = metrics(final, ye, row['K_hat_u'])
            known = np.isin(ye, D.KNOWN)
            rows.append(dict(**row, **result,
                             K_error=abs(row['K_hat_u'] - np.isin(D.UNKNOWN, ye).sum()).item(),
                             known_distance=float(distances[known].mean()),
                             unknown_distance=float(distances[~known].mean())))
        except Exception as error:
            traceback.print_exc()
            failures.append(dict(**row, error=f'evaluation: {type(error).__name__}: {error}'))
    save_json(args.out / 'failures.json', failures)
    if not args.smoke:
        save_json(args.out / 'runs.json', rows)
        save_csv(args.out / 'runs.csv', rows)
        save_csv(args.out / 'summary.csv', arm_summary(rows))
        save_csv(args.out / 'contrasts.csv', contrast_summary(rows, frozen_manifest))
    print(f'evaluation stage complete: {len(rows)} evaluated, {len(failures)} incomplete', flush=True)
    if args.smoke and failures:
        raise RuntimeError('Smoke evaluation failed')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('manifest', 'environment', 'predict', 'evaluate'))
    parser.add_argument('--data', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.stage == 'environment':
        save_json(args.out, environment())
        return
    if args.stage == 'manifest':
        save_json(args.out, manifest(args.data, args.smoke))
        return
    frozen = manifest(args.data, True) if args.smoke else verify_freeze(args.data)
    if args.stage == 'predict':
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        print(environment(), flush=True)
        predict(args, frozen)
    else:
        evaluate(args, frozen)


if __name__ == '__main__':
    main()
