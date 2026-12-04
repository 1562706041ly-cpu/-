"""Unit tests on synthetic signals (step 2). Writes tests_cs_v1.json."""
import json
import numpy as np
from common import *
import features as FT
import speed

rng = np.random.default_rng(0)
N = 240000
t = np.arange(N) / FS
res = {}


def col(sig):
    return np.repeat(sig[:, None], 4, 1)


# (a) order amplitudes
for label, fr in (('on_bin', 80 * FS / NSEG), ('off_bin_half', 80.5 * FS / NSEG), ('typical', 24.65)):
    amps = {1: 0.10, 2: 0.05, 3: 0.03}
    x = sum(a * np.sin(2 * np.pi * k * fr * t) for k, a in amps.items()) + 1e-5 * rng.standard_normal(N)
    o, _, _ = FT.record_long_features([col(x)], fr, 50.0)
    exp_d1 = 0.10 * G_MM / (2 * np.pi * fr)
    exp_d2 = (0.05 / 2) / 0.10
    exp_d3 = (0.03 / 3) / 0.10
    res[f'a_{label}'] = dict(f_r=fr, d1=o['d1_ch1'], d1_expected=exp_d1, d1_rel_err=o['d1_ch1'] / exp_d1 - 1,
                             d2=o['d2_ch1'], d2_expected=exp_d2, d3=o['d3_ch1'], d3_expected=exp_d3,
                             a1=o['a1_ch1'], a1_expected=np.sqrt(sum((a * G_MM / (2 * np.pi * k * fr)) ** 2 / 2
                                                                    for k, a in amps.items())))
# short-window: 1 kHz sine 0.1 g
xs = (0.1 * np.sin(2 * np.pi * 1000 * t[:2048]))[None, None, :].repeat(4, 1)
so = FT.short_features(xs)
res['a_short_a2_1kHz'] = dict(a2=float(so['a2'][0, 0]), expected=0.1 / np.sqrt(2), b5=float(so['b5'][0, 0]),
                              b5_expected=np.sqrt(2), c1=float(so['c1'][0, 0]))


# (b) bearing impact train at BPFO (motor 6309) with 3.5 kHz resonance
def impacts(fr, order, fres=3500.0, zeta=0.03, amp=0.5, jitter=0.01, noise=0.05):
    per = 1 / (order * fr)
    times = []
    tt = 0.01
    while tt < N / FS:
        times.append(tt)
        tt += per * (1 + jitter * rng.standard_normal())
    L = 400
    tau = np.arange(L) / FS
    h = np.exp(-zeta * 2 * np.pi * fres * tau) * np.sin(2 * np.pi * fres * np.sqrt(1 - zeta ** 2) * tau)
    x = np.zeros(N)
    for ti in times:
        i = int(ti * FS)
        if i + L < N:
            x[i:i + L] += amp * h
    return x + 0.02 * np.sin(2 * np.pi * fr * t) + noise * rng.standard_normal(N)


fr = 24.65
xf = impacts(fr, MO['BPFO'])
xh = 0.02 * np.sin(2 * np.pi * fr * t) + 0.05 * rng.standard_normal(N)
of, bl, _ = FT.record_long_features([col(xf)], fr, 49.975)
oh, _, _ = FT.record_long_features([col(xh)], fr, 49.975)
bands = bl['ch1']
res['b_bpfo'] = dict(
    fault={k: of[f'{k}_ch1'] for k in ('e1_k1_kg', 'e1_k2_kg', 'e1_k3_kg', 'e1_k1_iso', 'e2_k1_kg', 'e4_bpfo_k1_kg',
                                        'e3_envkurt_kg', 'e3_skmax_kg')},
    healthy={k: oh[f'{k}_ch1'] for k in ('e1_k1_kg', 'e1_k2_kg', 'e1_k3_kg', 'e1_k1_iso', 'e2_k1_kg', 'e4_bpfo_k1_kg',
                                          'e3_envkurt_kg', 'e3_skmax_kg')},
    kg_bands_selected=sorted(set(tuple(b) for b in bands)),
    resonance_in_band=all(b[1] <= 3500 <= b[2] for b in bands))

# (c) amplitude scaling: real pool windows + one real record, scale 3.7
z = np.load(POOL)
idx = np.where(z['record_key'] == '50|bearing bpfo 1|r1')[0]
Xw = z['X'][idx].astype(np.float64)
tab = FT.feature_table()
s1, s2 = FT.short_features(Xw), FT.short_features(3.7 * Xw)
recs = record_columns()
sig = [load_col(c) for c in recs['50|bearing bpfo 1|r1']]
sp = json.load(open(f'{ROOT}/speed_cs_v1.json'))['records']['50|bearing bpfo 1|r1']
l1, _, _ = FT.record_long_features(sig, sp['f_r'], sp['f_s'])
l2, _, _ = FT.record_long_features([3.7 * s for s in sig], sp['f_r'], sp['f_s'])
worstR, worstA = 0.0, 0.0
for r in tab:
    if r['unit'] == 'S':
        v1, v2 = s1[r['item']][:, FT.CH.index(r['channel'])], s2[r['item']][:, FT.CH.index(r['channel'])]
    else:
        v1, v2 = np.array([l1[r['name']]]), np.array([l2[r['name']]])
    if r['type'] == 'R':
        worstR = max(worstR, float(np.max(np.abs(v2 / v1 - 1))))
    else:
        worstA = max(worstA, float(np.max(np.abs(v2 / (3.7 * v1) - 1))))
res['c_scaling'] = dict(record='50|bearing bpfo 1|r1', n_windows=len(idx), max_rel_change_R=worstR,
                        max_rel_dev_A_from_linear=worstA)

# speed method on the paper's synthetic signal
syn, info = speed.synthetic_check()
res['speed_synthetic'] = dict(estimate=syn, true=24.545, paper=24.542)

ok = dict(
    a=all(abs(res[f'a_{l}']['d1_rel_err']) < 0.16 for l in ('on_bin', 'off_bin_half', 'typical'))
      and abs(res['a_on_bin']['d1_rel_err']) < 0.01 and abs(res['a_on_bin']['d2'] - 0.25) < 0.01,
    b=res['b_bpfo']['fault']['e1_k1_kg'] > 5 * res['b_bpfo']['healthy']['e1_k1_kg'] and res['b_bpfo']['resonance_in_band'],
    c=worstR < 1e-6 and worstA < 1e-6)
res['pass'] = ok
print(json.dumps(res, indent=1, default=float))
json.dump(res, open(f'{ROOT}/tests_cs_v1.json', 'w'), indent=1, default=float)
