"""Step 1: tacholess shaft speed (Bruinsma et al. 2025, Results in Engineering 27:106475)
and VFD output frequency f_s per record. No labels are used.

Bruinsma parameters as in the paper: channel 1 (motor NDE horizontal), 3 s blocks, Hann,
velocity spectrum, first 11 bins removed, slip 1-5 % of synchronous speed, n_max = 100,
step s = 0.05 Hz, Phase 3 threshold mean+std over 10 bins, funnel step s/100,
top-3 peaks below the 20th harmonic, score alpha = k * sum(a_p * p).
Each valid 12 s column gives 4 blocks; record estimate = median over blocks.
"""
import json
import sys
import time
import numpy as np
from common import *

S_STEP = 0.05
NMAX = 100
BLOCK = 60000           # 3 s
SKIP = 11
OVERALL_THR = {'100': 0.0040, '50': 0.0005}   # Bruinsma Table 3 (mm/s), Motor 2


def vel_spectrum(x, fs=FS):
    n = len(x)
    w = np.hanning(n)
    X = np.fft.rfft((x - x.mean()) * w)
    A = 2 * np.abs(X) / w.sum()
    f = np.fft.rfftfreq(n, 1 / fs)
    V = np.zeros_like(A)
    V[1:] = A[1:] * G_MM / (2 * np.pi * f[1:])
    V[:SKIP] = 0.0
    return f, V


def bruinsma(x, f_sync, fs=FS, s=S_STEP, nmax=NMAX, return_info=False):
    f, V = vel_spectrum(x, fs)
    df = f[1]
    nb = len(V)
    overall = np.sqrt(np.sum(V[f <= 1000] ** 2) / 2)   # RMS of velocity spectrum up to 1 kHz (mm/s)
    # Phase 1
    cand = np.arange(0.95 * f_sync, 0.99 * f_sync + 1e-9, s)
    n = np.arange(1, nmax + 1)
    idx = np.rint(np.outer(cand, n) / df).astype(int)
    idx = np.clip(idx, 0, nb - 1)
    score = V[idx].sum(1)
    fp1 = cand[np.argmax(score)]
    # Phase 2 local maxima within (n fp1 - n s, n fp1 + n s), edges rounded to closest bin
    keep = []
    for k in n:
        lo = int(np.rint((k * fp1 - k * s) / df))
        hi = int(np.rint((k * fp1 + k * s) / df))
        lo = max(lo, 1)
        hi = min(hi, nb - 2)
        if hi < lo:
            continue
        i = lo + int(np.argmax(V[lo:hi + 1]))
        if V[i] > V[i - 1] and V[i] > V[i + 1]:
            keep.append((k, i))
    # Phase 3 amplitude test: mean + std over 10 bins centred at i
    k3 = []
    for k, i in keep:
        seg = V[max(i - 5, 0):i + 5]
        if V[i] > seg.mean() + seg.std():
            k3.append((k, i))
    # Phase 4 parabolic interpolation
    P, F, A = [], [], []
    for k, i in k3:
        a, b, c = V[i - 1], V[i], V[i + 1]
        den = a - 2 * b + c
        d = 0.5 * (a - c) / den if den != 0 else 0.0
        P.append(k)
        F.append((i + d) * df)
        A.append(b - 0.25 * (a - c) * d)
    P, F, A = np.array(P), np.array(F), np.array(A)
    info = dict(fp1=fp1, n_phase2=len(keep), n_phase3=len(k3), overall=overall)
    low = np.where(P < 20)[0]
    if len(low) == 0:
        info['fallback_phase1'] = True
        return (fp1, info) if return_info else fp1
    top = low[np.argsort(A[low])[::-1][:3]]
    fund = F / P
    lo_c = min(fund[j] - s / P[j] for j in top)
    hi_c = max(fund[j] + s / P[j] for j in top)
    centres = np.arange(lo_c, hi_c + s / 200, s / 100)
    inside = np.abs(fund[None, :] - centres[:, None]) <= (s / P)[None, :]
    must = inside[:, top].any(1)
    kcount = inside.sum(1)
    alpha = kcount * (inside * (A * P)[None, :]).sum(1)
    alpha[~must] = -1
    best = alpha.max()
    j = np.where(alpha == best)[0]
    # centre of the first contiguous run of maximal score
    run = [j[0]]
    for q in j[1:]:
        if q == run[-1] + 1:
            run.append(q)
        else:
            break
    fr = float(centres[run].mean())
    info.update(alpha=float(best), k=int(kcount[run[0]]))
    return (fr, info) if return_info else fr


def fallback_rule(x, f_nom, fs=FS):
    """Feature-list section 1 fallback: f_r in [0.95, 1.02] x nominal maximising the joint 1x/2x/3x
    evidence (sum of velocity amplitudes at nearest bins) on a 65536-point Hann spectrum; step df/20."""
    f, V = vel_spectrum(x[:NSEG], fs)
    df = f[1]
    cand = np.arange(0.95 * f_nom, 1.02 * f_nom, df / 20)
    sc = sum(np.interp(k * cand, f, V) for k in (1, 2, 3))
    return float(cand[np.argmax(sc)])


def estimate_fs(cols, fr, f_nom_s):
    """VFD output frequency f_s: peak of the 2f_s line in the 12 s acceleration spectrum
    (power sum of motor channels ch1, ch2), searched in [0.98, 1.02] x 2 f_nom_s, excluding
    +-0.3 Hz around 4 f_r; parabolic interpolation; median over columns.
    Prominence = peak / median of the search band. If median prominence < 3 the nominal
    value is used and flagged (rule fixed before running)."""
    ests, proms = [], []
    for c in cols:
        x = load_col(c)
        n = x.shape[0]
        w = np.hanning(n)
        f = np.fft.rfftfreq(n, 1 / FS)
        df = f[1]
        P = sum(np.abs(np.fft.rfft((x[:, ch] - x[:, ch].mean()) * w)) ** 2 for ch in (0, 1))
        m = (f >= 0.98 * 2 * f_nom_s) & (f <= 1.02 * 2 * f_nom_s) & (np.abs(f - 4 * fr) > 0.3)
        ii = np.where(m)[0]
        i = ii[np.argmax(P[ii])]
        a, b, cc = np.sqrt(P[i - 1:i + 2])
        d = 0.5 * (a - cc) / (a - 2 * b + cc)
        ests.append((i + d) * df / 2)
        proms.append(P[i] / np.median(P[ii]))
    return float(np.median(ests)), float(np.median(proms)), ests


def synthetic_check():
    """Bruinsma 2025 section 4.1 synthetic signal (paper result: 24.542 Hz)."""
    ff = 24.545
    t = np.arange(int(3 * FS)) / FS
    a = [1, 0.8, 0.7, 0.2, 0.4, 0.6]
    b = [1, 2, 6, 18, 1.2, 3.1]
    y = sum(ai * np.sin(2 * np.pi * bi * ff * t) for ai, bi in zip(a, b))
    fr, info = bruinsma(y, 25.0, return_info=True)
    return fr, info


def main():
    t0 = time.time()
    syn, syninfo = synthetic_check()
    print(f'synthetic: estimate {syn:.4f} Hz (true 24.545, paper 24.542); info {syninfo}')
    recs = record_columns()
    out = {}
    for key, cols in sorted(recs.items()):
        dom = key.split('|')[0]
        f_sync = 2 * MAINS * SETTING[dom] / POLES
        f_nom = RATED_RPM / 60 * SETTING[dom]
        blocks, overalls, fb = [], [], []
        for c in cols:
            x = load_col(c)[:, 0]
            for b in range(len(x) // BLOCK):
                fr, info = bruinsma(x[b * BLOCK:(b + 1) * BLOCK], f_sync, return_info=True)
                blocks.append(fr)
                overalls.append(info['overall'])
            fb.append(fallback_rule(x, f_nom))
        blocks = np.array(blocks)
        fr = float(np.median(blocks))
        fs_est, prom, fs_cols = estimate_fs(cols, fr, MAINS * SETTING[dom])
        fs_flag = prom < 3
        out[key] = dict(domain=dom, n_cols=len(cols), n_blocks=len(blocks), f_r=fr,
                        rpm=fr * 60, block_iqr_hz=float(np.subtract(*np.percentile(blocks, [75, 25]))),
                        block_min=float(blocks.min()), block_max=float(blocks.max()),
                        min_overall_mm_s=float(min(overalls)),
                        below_overall_threshold=int(np.sum(np.array(overalls) < OVERALL_THR[dom])),
                        f_r_fallback=float(np.median(fb)),
                        f_s=float(MAINS * SETTING[dom]) if fs_flag else fs_est,
                        f_s_peak=fs_est, f_s_prominence=prom, f_s_nominal_used=bool(fs_flag),
                        f_s_cols=[float(v) for v in fs_cols],
                        blocks=[round(float(v), 5) for v in blocks],
                        dev_rpm=fr * 60 - OVERVIEW_RPM[dom],
                        outside_5rpm=bool(abs(fr * 60 - OVERVIEW_RPM[dom]) > 5))
        print(key, f"{fr*60:.2f} rpm  iqr {out[key]['block_iqr_hz']:.4f} Hz  fb {out[key]['f_r_fallback']*60:.2f}"
              f"  fs {fs_est:.3f} prom {prom:.1f}", flush=True)
    json.dump(dict(method='Bruinsma 2025 (faithful re-implementation)', s=S_STEP, nmax=NMAX,
                   block_s=BLOCK / FS, channel='ch1', synthetic=dict(estimate=syn, true=24.545, paper=24.542),
                   records=out, seconds=time.time() - t0),
              open(f'{ROOT}/speed_cs_v1.json', 'w'), indent=1)
    print('done', time.time() - t0)


if __name__ == '__main__':
    main()
