"""Handcrafted-feature check on the Motor-2 100 % pool (exploratory; numpy/scipy only).

Inputs : data-v2-work/pool/pool_motor2_100_ch1245.npz (2720 windows x 4 ch x 2048, raw amplitude)
         data-v2-work/pool/pool_motor2_100_ch1245_logspec.npy (student's log-spectrum, per-window z-score)
Outputs: handfeat/out/*.json|csv|txt
"""
import json, os, sys
import numpy as np
from scipy import signal, stats

ROOT = '/projects/sandbox'
OUT = os.path.join(ROOT, 'handfeat', 'out'); os.makedirs(OUT, exist_ok=True)
FS, L = 20000.0, 2048
P = np.load(os.path.join(ROOT, 'data-v2-work/pool/pool_motor2_100_ch1245.npz'))
X = P['X'].astype(np.float64); inst = np.array([str(s) for s in P['installation']]); ftype = np.array([str(s) for s in P['fault_type']])
idx = np.array([int(s.split()[-1]) for s in inst])          # installation index k (domain)
LS = np.load(os.path.join(ROOT, 'data-v2-work/pool/pool_motor2_100_ch1245_logspec.npy'))
CH = [1, 2, 4, 5]
CLASSES = ['healthy', 'impeller', 'pump bearing', 'motor BPFO', 'motor BPFI', 'soft foot']
log = open(os.path.join(OUT, 'log.txt'), 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); log.write(s + '\n'); log.flush()

# ---------------------------------------------------------------- 1. shaft frequency from data (zero-padded spectra)
NZ = 1 << 16
hann = signal.windows.hann(L, sym=False)
fz = np.fft.rfftfreq(NZ, 1 / FS)
def zp_mean_power(xs):  # xs (n, L)
    S = np.abs(np.fft.rfft((xs - xs.mean(-1, keepdims=True)) * hann, NZ)) ** 2
    return S.mean(0)
pr('== shaft-speed estimate (peak of zero-padded mean power spectrum, per installation, ch1..ch5)')
fr_est = {}
for name in sorted(set(inst)):
    m = inst == name; row = []
    for c in range(4):
        S = zp_mean_power(X[m, c])
        b = (fz > 20) & (fz < 30); f1 = fz[b][np.argmax(S[b])]
        # refine with harmonics 2..8 (peak near k*f1 within +-2 Hz*k) -> least-squares slope
        ks, fs_ = [1], [f1]
        for k in range(2, 9):
            bb = (fz > k * f1 - 3) & (fz < k * f1 + 3); fs_.append(fz[bb][np.argmax(S[bb])]); ks.append(k)
        ks, fs_ = np.array(ks), np.array(fs_)
        row.append((f1, float((ks * fs_).sum() / (ks * ks).sum())))
    fr_est[name] = row
    pr(f'{name:16s}', ' '.join(f'{a:6.2f}/{b:6.2f}' for a, b in row))
allfr = np.array([[b for a, b in v] for v in fr_est.values()])
pr('median harmonic-fit fr over installations and channels:', np.median(allfr).round(3), 'IQR', np.quantile(allfr, [.25, .75]).round(3))

# ---------------------------------------------------------------- 2. characteristic frequencies
fr = 1470 / 60.0
nb, d, Dp, a = 8, 17.46, 72.5, 0.0
r = d / Dp * np.cos(a)
CF = dict(fr=fr, FTF=fr / 2 * (1 - r), BPFO=nb / 2 * fr * (1 - r), BPFI=nb / 2 * fr * (1 + r), BSF=Dp / (2 * d) * fr * (1 - r * r))
CF['2BSF'] = 2 * CF['BSF']
pr('== characteristic frequencies at 1470 rpm (6309 standard geometry)'); [pr(f'  {k}: {v:.2f} Hz  ({v / fr:.4f} x fr)') for k, v in CF.items()]
json.dump(dict(CF=CF, fr_est_data=fr_est), open(os.path.join(OUT, 'freqs.json'), 'w'), indent=1)

# ---------------------------------------------------------------- 3. features
f = np.fft.rfftfreq(L, 1 / FS); df = f[1]
Xc = X - X.mean(-1, keepdims=True)
SPEC = np.abs(np.fft.rfft(Xc * hann, axis=-1)) ** 2            # raw-amplitude power spectrum (N,4,1025)
tot = SPEC[..., 1:].sum(-1)
names, cols, lost = [], [], []
def add(n, v, scale_dep):
    names.append(n); cols.append(np.asarray(v, float)); lost.append(bool(scale_dep))
def band(fc, hw=df * 1.01):
    return (f >= fc - hw) & (f <= fc + hw)
rms = np.sqrt((Xc ** 2).mean(-1)); pk = np.abs(Xc).max(-1); mabs = np.abs(Xc).mean(-1)
for c in range(4):
    t = f'ch{CH[c]}'
    x = Xc[:, c]
    add(f'{t}_rms', np.log(rms[:, c]), 1)
    add(f'{t}_p2p', np.log(x.max(-1) - x.min(-1)), 1)
    add(f'{t}_kurt', stats.kurtosis(x, axis=-1, fisher=False), 0)
    add(f'{t}_skew', stats.skew(x, axis=-1), 0)
    add(f'{t}_crest', pk[:, c] / rms[:, c], 0)
    add(f'{t}_impulse', pk[:, c] / mabs[:, c], 0)
    add(f'{t}_shape', rms[:, c] / mabs[:, c], 0)
    add(f'{t}_clearance', pk[:, c] / np.sqrt(np.abs(x)).mean(-1) ** 2, 0)
    S = SPEC[:, c]; St = tot[:, c]
    for k in range(1, 15):   # shaft harmonics (k=5..7 cover blade-pass candidates; 2x~50 Hz line, 4x~100 Hz)
        e = S[:, band(k * fr)].sum(-1)
        add(f'{t}_H{k}x_rel', np.log10(e / St), 0)
        add(f'{t}_H{k}x_abs', np.log10(e), 1)
    for lo, hi in [(0, 100), (100, 300), (300, 1000), (1000, 3000), (3000, 6000), (6000, 10000)]:
        b = (f >= lo) & (f < hi) & (f > 0)
        add(f'{t}_B{lo}-{hi}_rel', np.log10(S[:, b].sum(-1) / St), 0)
        add(f'{t}_B{lo}-{hi}_abs', np.log10(S[:, b].sum(-1)), 1)
    p = S[:, 1:] / St[:, None]; ff = f[1:]
    cen = (p * ff).sum(-1); add(f'{t}_spec_centroid', cen, 0)
    add(f'{t}_spec_spread', np.sqrt((p * (ff - cen[:, None]) ** 2).sum(-1)), 0)
    add(f'{t}_spec_entropy', -(p * np.log(p + 1e-30)).sum(-1) / np.log(p.shape[1]), 0)
    add(f'{t}_spec_flatness', np.exp(np.log(S[:, 1:] + 1e-30).mean(-1)) / S[:, 1:].mean(-1), 0)
    cs = np.cumsum(p, -1); add(f'{t}_rolloff85', ff[(cs < 0.85).sum(-1)], 0)
    # envelope spectra in two fixed bands
    for blo, bhi in [(500, 2000), (2000, 8000)]:
        sos = signal.butter(4, [blo, bhi], 'bandpass', fs=FS, output='sos')
        y = signal.sosfiltfilt(sos, x, axis=-1)
        env = np.abs(signal.hilbert(y, axis=-1)); env = env - env.mean(-1, keepdims=True)
        E = np.abs(np.fft.rfft(env * hann, axis=-1))
        ref = np.median(E[:, (f > 5) & (f < 500)], -1)
        for key in ['fr', 'FTF', 'BSF', '2BSF', 'BPFO', 'BPFI']:
            for h in ([1, 2] if key in ('BPFO', 'BPFI', 'fr') else [1]):
                fc = h * CF[key]
                add(f'{t}_env{blo}-{bhi}_{h if h > 1 else ""}{key}', np.log10(E[:, band(fc)].max(-1) / ref), 0)
        add(f'{t}_env{blo}-{bhi}_kurt', stats.kurtosis(y, axis=-1, fisher=False), 0)
for c in range(1, 4):
    add(f'rmsratio_ch{CH[c]}/ch1', np.log(rms[:, c] / rms[:, 0]), 1)
F = np.vstack(cols).T; names = np.array(names); lost = np.array(lost)
pr('features:', F.shape, 'scale-dependent (lost under per-window z-score):', int(lost.sum()))
np.savez_compressed(os.path.join(OUT, 'features.npz'), F=F, names=names, scale_dep=lost, inst=inst, ftype=ftype, idx=idx,
                    column=P['column'], start=P['start'])

# ---------------------------------------------------------------- 4. AUROC tables
def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0: return np.nan
    rk = stats.rankdata(np.concatenate([pos, neg]))
    return (rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
def sep(a):  # direction-free separation |AUC-0.5|*2
    return abs(a - 0.5) * 2
res = {}
H = ftype == 'healthy'
for cl in CLASSES[1:]:
    M = ftype == cl
    rows = []
    for j, n in enumerate(names):
        v = F[:, j]
        pooled = auc(v[M], v[H])
        sgn = 1 if pooled >= 0.5 else -1
        cross = [auc(v[M & (idx == i)], v[H & (idx == k)]) for i in sorted(set(idx[M])) for k in (1, 2, 3)]
        same = [auc(v[M & (idx == k)], v[H & (idx == k)]) for k in sorted(set(idx[M]))]
        cross_d = [c if sgn > 0 else 1 - c for c in cross]; same_d = [c if sgn > 0 else 1 - c for c in same]
        hh = [auc(v[H & (idx == i)], v[H & (idx == k)]) for i in (1, 2, 3) for k in (1, 2, 3) if i < k]
        rows.append(dict(feature=n, scale_dep=bool(lost[j]), pooled=pooled, dir=sgn, cross_min=min(cross_d), cross_med=float(np.median(cross_d)),
                         same=same_d, healthy_shift=max(sep(x) for x in hh)))
    rows.sort(key=lambda r: -r['cross_min'])
    res[cl] = rows
    pr(f'\n== {cl} vs healthy: top 15 by worst-case cross-installation AUROC (direction fixed by pooled AUROC)')
    pr(f'{"feature":34s} sd pooled  crossMin crossMed  same-inst            healthyShift')
    for r_ in rows[:15]:
        pr(f'{r_["feature"]:34s} {int(r_["scale_dep"])}  {r_["pooled"]:.3f}  {r_["cross_min"]:.3f}   {r_["cross_med"]:.3f}   '
           + ' '.join(f'{x:.2f}' for x in r_['same']) + f'   {r_["healthy_shift"]:.2f}')
    n_good = sum(r_['cross_min'] >= 0.9 for r_ in rows); n_good_si = sum(r_['cross_min'] >= 0.9 and not r_['scale_dep'] for r_ in rows)
    pr(f'features with crossMin >= 0.9: {n_good} (scale-invariant: {n_good_si}); >= 0.8: {sum(r_["cross_min"] >= 0.8 for r_ in rows)}')
json.dump(res, open(os.path.join(OUT, 'auroc.json'), 'w'), indent=0, default=float)

# ---------------------------------------------------------------- 5. same check on the student's log-spectrum bins
pr('\n== student log-spectrum (per-window z-scored, Hann, log|rfft|): impeller vs healthy, per-bin AUROC')
for c in range(4):
    best = []
    for b in range(1, 1025):
        v = LS[:, c, b].astype(float)
        p0 = auc(v[ftype == 'impeller'], v[H]); s = 1 if p0 >= .5 else -1
        cr = [auc(v[(ftype == 'impeller') & (idx == i)], v[H & (idx == k)]) for i in (1, 2, 3) for k in (1, 2, 3)]
        cr = [x if s > 0 else 1 - x for x in cr]
        best.append((min(cr), b * df, p0))
    best.sort(reverse=True)
    pr(f'ch{CH[c]} best bins (crossMin, Hz, pooled):', '; '.join(f'{a_:.2f}@{b_:.0f}Hz({p_:.2f})' for a_, b_, p_ in best[:6]))

# ---------------------------------------------------------------- 6. mean log-spectrum per class x installation at harmonic lines
pr('\n== mean raw log10 power at shaft harmonics (ch1 and ch5), per class and installation; dB re healthy same installation')
for c in (0, 3):
    pr(f'-- ch{CH[c]}  columns: k = 1..14 (k x {fr:.1f} Hz), value = 10*log10(mean band power) - healthy(same k)')
    hpow = {k: np.array([SPEC[(ftype == 'healthy') & (idx == k), c][:, band(h * fr)].sum(-1).mean() for h in range(1, 15)]) for k in (1, 2, 3)}
    pr('healthy abs dB      ' + '  '.join(' '.join(f'{10 * np.log10(v):5.1f}' for v in hpow[k][:8]) + ' |' for k in (1, 2, 3)))
    for cl in CLASSES[1:]:
        for k in sorted(set(idx[ftype == cl])):
            m = (ftype == cl) & (idx == k)
            pw = np.array([SPEC[m, c][:, band(h * fr)].sum(-1).mean() for h in range(1, 15)])
            pr(f'{cl:13s} {k}  ' + ' '.join(f'{10 * np.log10(pw[h] / hpow[k][h]):+5.1f}' for h in range(14)))
log.close()
