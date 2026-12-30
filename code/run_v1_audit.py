"""Generate the manifest, run predictions, or evaluate a completed prediction pass."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
import traceback

import numpy as np
import scipy
import sklearn
import torch

import ab_frozen as AF
import v1_audit_predict as P
import v1_data as D

ROOT = Path(__file__).resolve().parents[1]
FILES = ('ab_motor.npz', 'ab_gearm.npz', 'ab_hust.npz')
SEEDS = (0, 1, 2)
METRICS = ('acc_known', 'rec_unknown', 'H', 'acc_unknown_clu', 'nmi',
           'K_hat_u', 'K_error', 'frac_pred_unknown')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save_json(path, obj):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def make_manifest(data, smoke):
    files = ('ab_pump.npz',) if smoke else FILES
    runs = []
    inputs = {}
    for filename in files:
        units = D.list_units(data, filename)
        if len(units) != 12 or len(set(units)) != 12:
            raise ValueError(f'Expected 12 distinct units in {filename}')
        inputs[filename] = sha(data / filename)
        for unit in (units[:1] if smoke else units):
            for seed in ((0,) if smoke else SEEDS):
                runs.append(dict(dataset=filename, unit=unit, seed=seed))
    return dict(inputs=inputs, runs=runs, methods=list(P.METHODS))


def verify_freeze(data, include_inputs=True):
    freeze = load_json(ROOT / 'v1_audit_freeze.json')
    for filename, expected in freeze['sha256'].items():
        normalized = (ROOT / filename).read_bytes().replace(b'\r\n', b'\n')
        if hashlib.sha256(normalized).hexdigest() != expected:
            raise ValueError(f'Frozen file changed: {filename}')
    manifest = load_json(ROOT / 'v1_audit_manifest.json')
    if include_inputs:
        for filename, expected in manifest['inputs'].items():
            if sha(data / filename) != expected:
                raise ValueError(f'Frozen dataset changed: {filename}')
    return manifest


def predict(args, manifest):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rows, failures = [], []
    prediction_dir = args.out / 'predictions'
    prediction_dir.mkdir()
    reference = np.load(args.reference) if args.reference else None
    try:
        for index, run in enumerate(manifest['runs'], start=1):
            unit, seed = run['unit'], run['seed']
            print(f'predict {index}/{len(manifest["runs"])} {unit} seed={seed}', flush=True)
            keys = []
            try:
                data = D.load_inputs(args.data, unit, on_read=keys.append)
                raw = D.load_inputs(args.data, unit, standardize=False, on_read=keys.append)
                if keys != ['s', 'a', 'e', 'ys', 'lab'] * 2:
                    raise AssertionError('Unexpected prediction members')
                output = P.predict(data, raw, seed)
                if set(output) != set(P.METHODS):
                    raise AssertionError('Missing prediction method')
                if reference is not None:
                    np.testing.assert_array_equal(output['B0']['final'], reference[f'{unit}|s{seed}|final'])
            except Exception as error:
                traceback.print_exc()
                output = {method: {'error': f'{type(error).__name__}: {error}'} for method in P.METHODS}
            for method, record in output.items():
                row = dict(**run, method=method, members_read=keys)
                if 'error' in record:
                    failures.append(dict(**row, **record))
                    print(f'incomplete {unit} seed={seed} {method}: {record["error"]}', flush=True)
                    continue
                final = record.pop('final')
                name = f'{index:03d}-{method}.npy'
                np.save(prediction_dir / name, final, allow_pickle=False)
                rows.append(dict(**row, **record, prediction=name, prediction_sha256=sha(prediction_dir / name),
                                 input_sha256=manifest['inputs'][run['dataset']],
                                 n_source=len(data['Xs']), n_source_labeled=int(data['lab'].sum()),
                                 n_adapt=len(data['Xa']), n_eval=len(data['Xe'])))
    finally:
        if reference is not None:
            reference.close()
    save_json(args.out / 'prediction_records.json', rows)
    save_json(args.out / 'prediction_failures.json', failures)
    expected = len(manifest['runs']) * len(P.METHODS)
    if len(rows) + len(failures) != expected:
        raise AssertionError('Prediction accounting mismatch')
    print(f'prediction pass complete: {len(rows)}/{expected} written, {len(failures)} incomplete', flush=True)
    if args.smoke and failures:
        raise RuntimeError('Smoke prediction failed')


def metrics(final, labels, count):
    if not set(D.KNOWN).issubset(set(labels)) or not set(D.UNKNOWN).issubset(set(labels)):
        raise ValueError('Evaluation classes differ from the registered classes')
    if count == 0:
        known = np.isin(labels, D.KNOWN)
        accuracy = float(np.mean(final[known] == labels[known]))
        recall = float(np.mean(final[~known] >= 100))
        return dict(acc_known=accuracy, rec_unknown=recall,
                    H=2 * accuracy * recall / (accuracy + recall) if accuracy + recall else 0.,
                    acc_unknown_clu=None, nmi=None)
    out = AF.metrics(final, labels, D.KNOWN, D.UNKNOWN, count)
    return {key: out[key] for key in AF.METRICS}


def summary(rows):
    summaries = []
    for device in sorted({row['dataset'] for row in rows}):
        device_rows = [row for row in rows if row['dataset'] == device]
        b0 = {(row['unit'], row['seed']): row for row in device_rows if row['method'] == 'B0'}
        for method in P.METHODS:
            subset = [row for row in device_rows if row['method'] == method]
            record = dict(dataset=device, method=method, completed=len(subset))
            for metric in METRICS:
                values = [row[metric] for row in subset if row[metric] is not None]
                record[metric] = float(np.mean(values)) if values else None
                differences = {}
                for row in subset:
                    reference = b0.get((row['unit'], row['seed']))
                    if reference and row[metric] is not None and reference[metric] is not None:
                        differences.setdefault(row['unit'], []).append(row[metric] - reference[metric])
                unit_means = [np.mean(values) for values in differences.values()]
                delta_name = f'{metric}_delta_vs_B0'
                record[delta_name] = float(np.mean(unit_means)) if unit_means else None
                record[f'{delta_name}_n_units'] = len(unit_means)
                record[f'{delta_name}_unit_sd'] = float(np.std(unit_means, ddof=1)) if len(unit_means) > 1 else None
            summaries.append(record)
    return summaries


def evaluate(args, manifest):
    predicted = load_json(args.out / 'prediction_records.json')
    failures = load_json(args.out / 'prediction_failures.json')
    expected = {(r['unit'], r['seed'], method) for r in manifest['runs'] for method in P.METHODS}
    observed = [(r['unit'], r['seed'], r['method']) for r in predicted + failures]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError('Evaluation cannot precede the complete prediction pass')
    for row in predicted:
        if sha(args.out / 'predictions' / row['prediction']) != row['prediction_sha256']:
            raise ValueError('A recorded prediction file changed')
    rows = []
    # Target labels are first read here, after the predictions have been persisted and checked.
    labels = {}
    for row in predicted:
        try:
            if row['unit'] not in labels:
                labels[row['unit']] = D.load_eval_labels(args.data, row['unit'])['ye']
            final = np.load(args.out / 'predictions' / row['prediction'], allow_pickle=False)
            if final.shape != labels[row['unit']].shape:
                raise ValueError('Prediction/label shape mismatch')
            count = row['K_hat_u']
            evaluated = metrics(final, labels[row['unit']], count)
            rows.append(dict(**row, **evaluated,
                             K_error=abs(count - int(np.isin(D.UNKNOWN, labels[row['unit']]).sum()))))
        except Exception as error:
            traceback.print_exc()
            failures.append(dict(**row, error=f'evaluation: {type(error).__name__}: {error}'))
    if not args.smoke:
        save_json(args.out / 'runs.json', rows)
        save_csv(args.out / 'runs.csv', rows)
        save_csv(args.out / 'summary.csv', summary(rows))
    save_json(args.out / 'failures.json', failures)
    print(f'evaluation pass complete: {len(rows)}/{len(expected)} checked, {len(failures)} incomplete', flush=True)
    if args.smoke and failures:
        raise RuntimeError('Smoke evaluation failed')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('manifest', 'predict', 'evaluate'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    if args.stage == 'manifest':
        save_json(args.out, make_manifest(args.data, args.smoke))
        return
    manifest = make_manifest(args.data, True) if args.smoke else verify_freeze(args.data)
    if args.stage == 'predict':
        args.out.mkdir(parents=True, exist_ok=False)
        print(dict(platform=platform.platform(), python=sys.version.split()[0], numpy=np.__version__,
                   scipy=scipy.__version__, sklearn=sklearn.__version__, torch=torch.__version__), flush=True)
        predict(args, manifest)
    else:
        evaluate(args, manifest)


if __name__ == '__main__':
    main()
