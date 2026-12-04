"""Phase-continuity check at every boundary between consecutive 12 s columns (label-free, from the raw cache).

Purpose: decide whether the nominal record definition (column // 5) matches the real measurement boundaries, i.e.
whether the R1-merged rule of data-da-v2 (merging nominal and phase-jump measurements) is needed at 50 %.

Method, per folder (domain, installation), using all columns (valid and excluded caches):
  1. shaft frequency f_c of every column: peak of the summed power spectrum of the 4 channels (mean removed, Hann
     window, zero-padded x8) within +-5 % of the nominal 1x (24.67 Hz at 100 %, 12.33 Hz at 50 %), parabolic
     interpolation.
  2. boundary c -> c+1: f = (f_c + f_{c+1}) / 2; complex amplitude at f of the last 1 s of column c and of the first
     1 s of column c+1, both with the time origin at the boundary (sample 240000 of column c == sample 0 of c+1 if
     the recording is continuous); jump = |angle(A_head / A_tail)| per channel; statistic = median over channels.
  3. continuous if statistic < THRESH (rad).  measurement_of_column: a new measurement starts after every
     discontinuous boundary.
Validation: on 100 % the result is compared with the phase-jump metadata of data-da-v2
(deliver_data_v2/tools/phase_jump_meta/Motor-2_100), which was produced by a different implementation.
Output: phase_check_cs_v1.json
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_cs_v1 import (COL_LEN, COLS_PER_RECORD, DOMAINS, FS, INSTALLATIONS, ROOT, col_file, dump_json,  # noqa
                          load_json)

NOMINAL_1X = {'100': 1480 / 60.0, '50': 740 / 60.0}
SEG = FS                    # 1 s on each side of the boundary
BAND = 0.05                 # search band for the 1x peak, +-5 % of nominal
THRESH = 1.0                # rad
PJ_REF = '/projects/sandbox/deliver_data_v2/tools/phase_jump_meta/Motor-2_100'


def load_col(dom, inst, c):
    for v in (True, False):
        p = col_file(dom, inst, c, v)
        if os.path.exists(p):
            return np.load(p)
    raise FileNotFoundError(f'{dom}/{inst}/col {c}')


def shaft_freq(a, f0, half_band=None, pad=8):
    x = (a - a.mean(0)).astype(np.float64) * np.hanning(len(a))[:, None]
    n = pad * len(a)
    P = (np.abs(np.fft.rfft(x, n, axis=0)) ** 2).sum(1)
    fr = np.fft.rfftfreq(n, 1 / FS)
    hb = BAND * f0 if half_band is None else half_band
    sel = np.where((fr > f0 - hb) & (fr < f0 + hb))[0]
    k = sel[np.argmax(P[sel])]
    y0, y1, y2 = np.log(P[k - 1:k + 2])
    d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return float(fr[k] + d * (fr[1] - fr[0]))


def amp(seg, t, f):
    s = seg - seg.mean(0)
    return (s * np.exp(-2j * np.pi * f * t)[:, None]).sum(0)


def check_folder(dom, inst, ncol):
    f0 = NOMINAL_1X[dom]
    freqs, jumps = [], []
    prev = load_col(dom, inst, 0).astype(np.float64)
    freqs.append(shaft_freq(prev, f0))
    t_tail = (np.arange(COL_LEN - SEG, COL_LEN) - COL_LEN) / FS
    t_head = np.arange(SEG) / FS
    for c in range(1, ncol):
        cur = load_col(dom, inst, c).astype(np.float64)
        freqs.append(shaft_freq(cur, f0))
        f = 0.5 * (freqs[-1] + freqs[-2])
        d = np.angle(amp(cur[:SEG], t_head, f) / amp(prev[-SEG:], t_tail, f))
        jumps.append(float(np.median(np.abs(d))))
        prev = cur
    meas = [0]
    for j in jumps:
        meas.append(meas[-1] + (1 if j >= THRESH else 0))
    return freqs, jumps, meas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase_check_cs_v1.json'))
    a = ap.parse_args()
    man = load_json(os.path.join(ROOT, 'raw_cache', 'manifest_raw_cache_cs_v1.json'))
    out = dict(method=__doc__.strip(), threshold_rad=THRESH, folders={})
    for dom in DOMAINS:
        for inst in INSTALLATIONS:
            ncol = man['entries'][f'{dom}|{inst}']['n_columns']
            freqs, jumps, meas = check_folder(dom, inst, ncol)
            nominal_bound = [b for b in range(ncol - 1) if (b + 1) % COLS_PER_RECORD == 0]
            detected = [b for b, j in enumerate(jumps) if j >= THRESH]
            r = dict(n_columns=ncol, shaft_freq_hz=[round(x, 4) for x in freqs],
                     median_phase_jump=[round(x, 3) for x in jumps], measurement_of_column=meas,
                     nominal_boundaries=nominal_bound, detected_boundaries=detected,
                     detected_not_nominal=sorted(set(detected) - set(nominal_bound)),
                     nominal_not_detected=sorted(set(nominal_bound) - set(detected)))
            if dom == '100' and os.path.exists(os.path.join(PJ_REF, f'{inst}.json')):
                ref = load_json(os.path.join(PJ_REF, f'{inst}.json'))['measurement_of_column']
                rb = [b for b in range(len(ref) - 1) if ref[b + 1] != ref[b]]
                r['ref_boundaries_da_v2'] = rb
                r['agrees_with_da_v2'] = rb == detected
            out['folders'][f'{dom}|{inst}'] = r
            print(f"{dom:>3} {inst:<15} detected-not-nominal {r['detected_not_nominal']} "
                  f"nominal-not-detected {r['nominal_not_detected']} "
                  f"{'agree_v2=' + str(r.get('agrees_with_da_v2')) if dom == '100' else ''}", flush=True)
    dump_json(out, a.out)


if __name__ == '__main__':
    main()
