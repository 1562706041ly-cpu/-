"""Technical validity check of one finished run (A2.1 section 8): result file present, readable, right number of
steps, evaluated windows present, thresholds finite. A low or nan H is NOT a failure.
Usage: python check_run.py --root runs_paderborn --tag DA2_E4_C1_f1_seed0 --steps 1500 [--smoke]
Exit 0 = technically valid."""
import argparse
import json
import math
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='runs_paderborn')
ap.add_argument('--tag', required=True)
ap.add_argument('--steps', type=int, default=1500)
ap.add_argument('--smoke', action='store_true', help='smoke run: the step count is not compared')
a = ap.parse_args()


def fail(msg):
    print(f'[check_run] INVALID {a.tag}: {msg}')
    sys.exit(1)


path = os.path.join(a.root, a.tag, 'results_exp2.json')
if not os.path.exists(path):
    fail('results_exp2.json missing')
try:
    r = json.load(open(path, encoding='utf-8'))
except Exception as e:
    fail(f'unreadable json: {e!r}')
if not r:
    fail('empty result')
for key, v in r.items():
    try:
        o, m = v['openset']['V'], v['M2_GCD+半监督KMeans']['V']
        n_val, n_unl = v['n_val'], v['n_unlabeled']
    except KeyError as e:
        fail(f'{key}: missing field {e}')
    if n_val <= 0 or n_unl <= 0:
        fail(f'{key}: empty evaluation or unlabelled set')
    for name in ('known_acc', 'known_false_unk'):
        if not isinstance(o.get(name), (int, float)) or not math.isfinite(o[name]):
            fail(f'{key}: openset.V.{name} not finite')
    da = v.get('da_v2')
    if da is None:
        continue                      # baselines may use their own block; the fields above are the contract
    sch = da.get('schedule', {})
    if not a.smoke and 'steps' in sch and sch['steps'] != a.steps:
        fail(f'{key}: trained {sch["steps"]} steps, expected {a.steps}')
    th = da.get('thresholds')
    if th is not None and not all(math.isfinite(th[k]) for k in ('t_hi', 't_lo', 't_guard')):
        fail(f'{key}: non-finite thresholds')
print(f'[check_run] OK {a.tag}')
