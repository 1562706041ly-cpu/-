"""Step 2: the 260 features of 特征清单_v1.md (v1.0).

Short-window (S) features per 2048-sample pool window; long-segment (L) features per record
(65536-point segments, 50 % overlap, inside each valid 12 s column, Hann; per-segment feature
values, median over the record's segments).
"""
import json
import os
import sys
import time
import numpy as np
from scipy import signal, stats
from common import *

CH = ['ch1', 'ch2', 'ch4', 'ch5']
ISO4K = (4000 / np.sqrt(2), 4000 * np.sqrt(2))     # 2828.4-5656.9 Hz
KG_RANGE = (1000.0, 9500.0)
KG_MAXLEVEL = int(os.environ.get('KG_MAXLEVEL', '5'))

# ----------------------------------------------------------------------------- names
# per-channel feature items, in list order: (id, group, unit S/L, type A/R, star)
PER_CH = [
    ('a1', 'a', 'L', 'A', 0), ('a2', 'a', 'S', 'A', 0), ('a3', 'a', 'S', 'A', 0),
    ('a4', 'a', 'S', 'A', 0), ('a5', 'a', 'S', 'A', 1),
    ('b1', 'b', 'S', 'A', 0), ('b2', 'b', 'S', 'A', 0), ('b3', 'b', 'S', 'R', 0), ('b4', 'b', 'S', 'R', 0),
    ('b5', 'b', 'S', 'R', 0), ('b6', 'b', 'S', 'R', 0), ('b7', 'b', 'S', 'R', 0), ('b8', 'b', 'S', 'R', 0),
    ('c1', 'c', 'S', 'R', 0), ('c2', 'c', 'S', 'R', 0), ('c3', 'c', 'S', 'R', 0), ('c4_skew', 'c', 'S', 'R', 0),
    ('c4_kurt', 'c', 'S', 'R', 0), ('c5', 'c', 'S', 'R', 1), ('c6_low', 'c', 'S', 'R', 0),
    ('c6_mid', 'c', 'S', 'R', 0), ('c6_high', 'c', 'S', 'R', 0),
    ('d1', 'd', 'L', 'A', 0), ('d2', 'd', 'L', 'R', 0), ('d3', 'd', 'L', 'R', 0), ('d4', 'd', 'L', 'R', 0),
    ('d5', 'd', 'L', 'R', 0), ('d6_half', 'd', 'L', 'R', 0), ('d6_third', 'd', 'L', 'R', 0),
    ('d7_bpf', 'd', 'L', 'R', 0), ('d7_2bpf', 'd', 'L', 'R', 0), ('d8', 'd', 'L', 'R', 1),
]
E_ITEMS = ['e1_k1', 'e1_k2', 'e1_k3', 'e2_k1', 'e2_k2', 'e2_k3', 'e2_sb', 'e3_envkurt', 'e3_skmax',
           'e4_bpfo_k1', 'e4_bpfo_k2', 'e4_bpfo_k3', 'e4_bpfi_k1', 'e4_bpfi_k2', 'e4_bpfi_k3']
for it in E_ITEMS:
    for band in ('kg', 'iso'):
        PER_CH.append((f'{it}_{band}', 'e', 'L', 'R', 0))
PER_CH += [('f1', 'f', 'L', 'R', 1), ('f2', 'f', 'L', 'R', 1)]
CROSS = [('g1_motorHV', 'g', 'L', 'R', 0), ('g1_pumpHV', 'g', 'L', 'R', 0),
         ('g2_ch1ch4', 'g', 'L', 'R', 1), ('g2_ch2ch5', 'g', 'L', 'R', 1)]


def feature_table():
    """Global order = list order of the item, then channel (used for 'lower-numbered' rule)."""
    rows = []
    for it, g, u, t, s in PER_CH:
        for c in CH:
            rows.append(dict(name=f'{it}_{c}', item=it, group=g, unit=u, type=t, star=s, channel=c))
    for it, g, u, t, s in CROSS:
        rows.append(dict(name=it, item=it, group=g, unit=u, type=t, star=s, channel='x'))
    return rows


# ----------------------------------------------------------------------------- short-window
def short_features(X):
    """X: (n, 4, 2048) float -> dict item -> (n, 4)"""
    X = X.astype(np.float64)
    X = X - X.mean(-1, keepdims=True)
    n = X.shape[-1]
    F = np.fft.rfft(X, axis=-1)
    f = np.fft.rfftfreq(n, 1 / FS)

    def band(lo, hi):
        m = (f >= lo) & (f <= hi)
        return np.fft.irfft(F * m, n=n, axis=-1)

    out = {}
    x10 = band(10, 9500)
    out['a2'] = np.sqrt((x10 ** 2).mean(-1))
    out['a3'] = np.abs(x10).max(-1)
    out['a4'] = np.sqrt((band(*ISO4K) ** 2).mean(-1))
    out['a5'] = np.sqrt((band(ISO4K[1], 9500) ** 2).mean(-1))
    rms = np.sqrt((X ** 2).mean(-1))
    pk = np.abs(X).max(-1)
    ma = np.abs(X).mean(-1)
    ra = np.sqrt(np.abs(X)).mean(-1) ** 2
    out['b1'] = X.std(-1)
    out['b2'] = ra
    out['b3'] = stats.skew(X, axis=-1)
    out['b4'] = stats.kurtosis(X, axis=-1, fisher=False)
    out['b5'] = pk / rms
    out['b6'] = pk / ra
    out['b7'] = rms / ma
    out['b8'] = pk / ma
    fw, P = signal.welch(X, fs=FS, window='hann', nperseg=512, noverlap=256, axis=-1)
    m = fw <= 9500
    fw, P = fw[m], P[..., m]
    tot = P.sum(-1)
    c1 = (fw * P).sum(-1) / tot
    out['c1'] = c1
    out['c2'] = np.sqrt((((fw - c1[..., None]) ** 2) * P).sum(-1) / tot)
    out['c3'] = np.sqrt(((fw ** 2) * P).sum(-1) / tot)
    out['c4_skew'] = stats.skew(P, axis=-1)
    out['c4_kurt'] = stats.kurtosis(P, axis=-1, fisher=False)
    p = P / tot[..., None]
    out['c5'] = -(p * np.log(np.where(p > 0, p, 1))).sum(-1) / np.log(P.shape[-1])
    out['c6_low'] = P[..., (fw >= 10) & (fw < 1000)].sum(-1) / tot
    out['c6_mid'] = P[..., (fw >= 1000) & (fw < 5000)].sum(-1) / tot
    out['c6_high'] = P[..., (fw >= 5000) & (fw <= 9500)].sum(-1) / tot
    return out


# ----------------------------------------------------------------------------- kurtogram
def kurtogram_bands(maxlevel=KG_MAXLEVEL, fs=FS):
    """1/3-binary tree of Antoni (2007): levels 0, 1, 1.6, 2, 2.6, ..., maxlevel.
    Integer level k: 2^k bands of width fs/2^(k+1); level k+0.585: 3*2^(k-1) bands."""
    out = []
    nyq = fs / 2
    levels = [(0.0, 1)]
    for k in range(1, maxlevel + 1):
        levels.append((float(k), 2 ** k))
        if k < maxlevel:
            levels.append((k + np.log2(3) - 1, 3 * 2 ** (k - 1)))
    for lev, nb in levels:
        bw = nyq / nb
        for i in range(nb):
            lo, hi = i * bw, (i + 1) * bw
            fc = 0.5 * (lo + hi)
            if KG_RANGE[0] <= fc <= KG_RANGE[1]:
                out.append((lev, max(lo, KG_RANGE[0]), min(hi, KG_RANGE[1])))
    return out


KG_BANDS = kurtogram_bands()


def sk_complex(c):
    p = np.abs(c) ** 2
    return float((p ** 2).mean() / p.mean() ** 2 - 2)


# ----------------------------------------------------------------------------- long segment
def peak_in(fr_grid, S, f0, rel, df):
    """max of S over bins with centre in [f0(1-rel), f0(1+rel)], always including nearest bin."""
    lo = int(np.ceil(f0 * (1 - rel) / df))
    hi = int(np.floor(f0 * (1 + rel) / df))
    i0 = int(np.rint(f0 / df))
    lo, hi = min(lo, i0), max(hi, i0)
    return S[lo:hi + 1].max(), S[lo:hi + 1]


def segment_features(x, fr, fs_e, maxlevel_bands=None):
    """x: (65536,) one channel. Returns dict item -> value (per-channel L items)."""
    bands = KG_BANDS if maxlevel_bands is None else maxlevel_bands
    N = len(x)
    x = x - x.mean()
    w = np.hanning(N)
    df = FS / N
    f = np.arange(N // 2 + 1) * df
    Xw = np.fft.rfft(x * w)
    Aacc = 2 * np.abs(Xw) / w.sum()
    V = np.zeros_like(Aacc)
    V[1:] = Aacc[1:] * G_MM / (2 * np.pi * f[1:])
    psd = 2 * np.abs(Xw) ** 2 / (FS * (w ** 2).sum())
    m = (f >= 10) & (f <= 1000)
    a1 = np.sqrt(np.sum(psd[m] * (G_MM / (2 * np.pi * f[m])) ** 2) * df)
    o = {'a1': a1}

    def A(fq):
        return peak_in(f, V, fq, 0.01, df)[0]

    A1 = A(fr)
    o['d1'] = A1
    o['d2'] = A(2 * fr) / A1
    o['d3'] = A(3 * fr) / A1
    hk = np.array([A(k * fr) for k in (2, 3, 5, 6, 7, 8, 9, 10)])
    o['d4'] = hk.sum() / A1
    o['d5'] = float((hk > 0.2 * A1).sum())
    o['d6_half'] = A(0.5 * fr) / A1
    o['d6_third'] = A(fr / 3) / A1
    bpf = Z_BLADES * fr
    Abpf = A(bpf)
    o['d7_bpf'] = Abpf / a1
    o['d7_2bpf'] = A(2 * bpf) / a1
    o['d8'] = (A(bpf - fr) + A(bpf + fr)) / Abpf
    A2fs = A(2 * fs_e)
    o['f1'] = A2fs / A1
    o['f2'] = (A(2 * fs_e - fr) + A(2 * fs_e + fr)) / A2fs

    # envelope: unwindowed FFT for band selection / demodulation
    Xr = np.fft.rfft(x)
    sk = []
    for lev, lo, hi in bands:
        i0, i1 = int(np.ceil(lo / df)), int(np.floor(hi / df))
        c = np.fft.ifft(Xr[i0:i1 + 1])
        sk.append(sk_complex(c))
    j = int(np.argmax(sk))
    sel = {'kg': (bands[j][1], bands[j][2], sk[j]), 'iso': (ISO4K[0], ISO4K[1], None)}
    wE = np.hanning(N)
    for tag, (lo, hi, skv) in sel.items():
        i0, i1 = int(np.ceil(lo / df)), int(np.floor(hi / df))
        Z = np.zeros(N, complex)
        Z[i0:i1 + 1] = 2 * Xr[i0:i1 + 1]
        z = np.fft.ifft(Z)
        if skv is None:
            skv = sk_complex(np.fft.ifft(Xr[i0:i1 + 1]))
        env = np.abs(z)
        se = env ** 2
        S = 2 * np.abs(np.fft.rfft((se - se.mean()) * wE)) / wE.sum()

        def R(fq):
            pk, seg = peak_in(f, S, fq, 0.02, df)
            return pk / np.median(seg)

        def Pk(fq, halfw):
            lo_, hi_ = int(np.ceil((fq - halfw) / df)), int(np.floor((fq + halfw) / df))
            i0_ = int(np.rint(fq / df))
            return S[min(lo_, i0_):max(hi_, i0_) + 1].max()

        bo, bi = MO['BPFO'] * fr, MO['BPFI'] * fr
        for k in (1, 2, 3):
            o[f'e1_k{k}_{tag}'] = R(k * bo)
        for k in (1, 2, 3):
            o[f'e2_k{k}_{tag}'] = R(k * bi)
        hw = 0.02 * bi
        o[f'e2_sb_{tag}'] = (Pk(bi - fr, hw) + Pk(bi + fr, hw)) / Pk(bi, hw)
        o[f'e3_envkurt_{tag}'] = float(stats.kurtosis(env, fisher=False))
        o[f'e3_skmax_{tag}'] = skv
        for k in (1, 2, 3):
            o[f'e4_bpfo_k{k}_{tag}'] = R(k * PO['BPFO'] * fr)
        for k in (1, 2, 3):
            o[f'e4_bpfi_k{k}_{tag}'] = R(k * PO['BPFI'] * fr)
        if tag == 'kg':
            o['_kg_band'] = (bands[j][0], lo, hi)
    return o


def record_long_features(signals, fr, fs_e):
    """signals: list of (240000, 4) arrays (valid columns of one record).
    Returns dict name -> value (per-channel L items + cross-channel), and band log."""
    per = {c: [] for c in range(4)}
    for x in signals:
        for s0 in range(0, x.shape[0] - NSEG + 1, HOP):
            for c in range(4):
                per[c].append(segment_features(x[s0:s0 + NSEG, c], fr, fs_e))
    out, bandlog = {}, {}
    Litems = [it for it, g, u, t, s in PER_CH if u == 'L']
    for c in range(4):
        for it in Litems:
            out[f'{it}_{CH[c]}'] = float(np.median([d[it] for d in per[c]]))
        bandlog[CH[c]] = [d['_kg_band'] for d in per[c]]
        # g2 helper: per-segment motor-bearing envelope evidence (mean of e1_k1, e2_k1, kurtogram band)
        out[f'_g2_{CH[c]}'] = float(np.median([0.5 * (d['e1_k1_kg'] + d['e2_k1_kg']) for d in per[c]]))
    out['g1_motorHV'] = out['a1_ch1'] / out['a1_ch2']
    out['g1_pumpHV'] = out['a1_ch4'] / out['a1_ch5']
    out['g2_ch1ch4'] = out['_g2_ch1'] / out['_g2_ch4']
    out['g2_ch2ch5'] = out['_g2_ch2'] / out['_g2_ch5']
    nseg = len(per[0])
    return out, bandlog, nseg


def _work(args):
    key, cols, fr, fs_e = args
    t = time.time()
    sig = [load_col(c) for c in cols]
    out, bandlog, nseg = record_long_features(sig, fr, fs_e)
    return key, out, bandlog, nseg, time.time() - t


def main():
    import multiprocessing as mp
    t0 = time.time()
    assert sha256(FEATLIST) == FEATLIST_SHA
    sp = json.load(open(f'{ROOT}/speed_cs_v1.json'))['records']
    recs = record_columns()
    keys = sorted(recs)
    jobs = [(k, recs[k], sp[k]['f_r'], sp[k]['f_s']) for k in keys]
    # timing of one record first
    k1 = max(keys, key=lambda k: len(recs[k]))
    _, _, _, nseg1, dt1 = _work((k1, recs[k1], sp[k1]['f_r'], sp[k1]['f_s']))
    tot_cols = sum(len(v) for v in recs.values())
    proj = dt1 / len(recs[k1]) * tot_cols
    print(f'timing: record {k1} ({len(recs[k1])} cols, {nseg1} segments x 4 ch) {dt1:.1f} s; '
          f'projected total single-core {proj/60:.1f} min ({tot_cols} cols), /8 cores ~{proj/8/60:.1f} min', flush=True)
    if '--time-only' in sys.argv:
        return
    with mp.Pool(8) as pool:
        res = {}
        for key, out, bandlog, nseg, dt in pool.imap_unordered(_work, jobs):
            res[key] = (out, bandlog, nseg)
            print(f'{key} {nseg} seg {dt:.1f}s', flush=True)
    # short features
    z = np.load(POOL)
    X = z['X']
    sf = {}
    for i in range(0, len(X), 512):
        o = short_features(X[i:i + 512])
        for k, v in o.items():
            sf.setdefault(k, []).append(v)
    sf = {k: np.concatenate(v, 0) for k, v in sf.items()}
    table = feature_table()
    rk = z['record_key']
    F = np.zeros((len(X), len(table)))
    for j, r in enumerate(table):
        if r['unit'] == 'S':
            F[:, j] = sf[r['item']][:, CH.index(r['channel'])]
        else:
            F[:, j] = np.array([res[k][0][r['name']] for k in rk])
    names = np.array([r['name'] for r in table])
    np.savez_compressed(f'{ROOT}/features_cs_v1.npz', F=F.astype(np.float64), names=names,
                        group=np.array([r['group'] for r in table]), unit=np.array([r['unit'] for r in table]),
                        type=np.array([r['type'] for r in table]), star=np.array([r['star'] for r in table]),
                        item=np.array([r['item'] for r in table]), channel=np.array([r['channel'] for r in table]),
                        domain=z['domain'], installation=z['installation'], class_name=z['class_name'],
                        record_key=rk, column=z['column'], start=z['start'],
                        pool_sha256=sha256(POOL), featlist_sha256=FEATLIST_SHA, kg_maxlevel=KG_MAXLEVEL)
    json.dump(dict(n_features=len(table), features=table, featlist_sha256=FEATLIST_SHA,
                   kg_maxlevel=KG_MAXLEVEL, n_kg_bands=len(KG_BANDS),
                   motor_bearing=MOTOR_BRG, motor_orders=MO, pump_bearing=PUMP_BRG, pump_orders=PO,
                   Z=Z_BLADES), open(f'{ROOT}/feature_names_cs_v1.json', 'w'), indent=1, ensure_ascii=False)
    # band log summary (small)
    bl = {k: {c: [list(map(float, b)) for b in v[1][c]] for c in CH} for k, v in res.items()}
    json.dump(dict(per_record_segments={k: v[2] for k, v in res.items()}, kg_bands=bl),
              open(f'{ROOT}/kurtogram_bands_cs_v1.json', 'w'))
    print('nan/inf count', int((~np.isfinite(F)).sum()), 'total', time.time() - t0)


if __name__ == '__main__':
    main()
