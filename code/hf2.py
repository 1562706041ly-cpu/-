"""Follow-up checks: harmonic-sum shaft-speed estimate, the ~8.16 kHz line, and blade-pass candidates."""
import numpy as np, os, json
from scipy import signal
ROOT = '/projects/sandbox'; OUT = os.path.join(ROOT, 'handfeat', 'out')
P = np.load(os.path.join(ROOT, 'data-v2-work/pool/pool_motor2_100_ch1245.npz'))
X = P['X'].astype(np.float64); inst = np.array([str(s) for s in P['installation']]); ft = np.array([str(s) for s in P['fault_type']])
col, st = P['column'], P['start']
LS = np.load(os.path.join(ROOT, 'data-v2-work/pool/pool_motor2_100_ch1245_logspec.npy'))
FS, L = 20000.0, 2048; f = np.fft.rfftfreq(L, 1 / FS)
out = open(os.path.join(OUT, 'log2.txt'), 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); out.write(s + '\n')

# 1. harmonic-sum estimate on contiguous runs of 3 windows (6144 samples, 3.26 Hz resolution), zero padded
NZ = 1 << 17; fz = np.fft.rfftfreq(NZ, 1 / FS)
grid = np.arange(23.5, 25.8, 0.01)
pr('== harmonic-sum shaft frequency (runs of 3 contiguous windows; k = 3..12, ch2 and ch4); and 50 Hz-line check')
est = {}
for n in sorted(set(inst)):
    m = np.where(inst == n)[0]; segs = []
    for c in np.unique(col[m]):
        mm = m[col[m] == c]; o = np.argsort(st[mm]); mm = mm[o]; s = st[mm]
        for i in range(len(s) - 2):
            if s[i + 1] - s[i] == 2048 and s[i + 2] - s[i + 1] == 2048:
                segs.append(np.concatenate([X[mm[i]], X[mm[i + 1]], X[mm[i + 2]]], -1))
    if not segs:
        pr(f'{n:16s} no 3-window runs'); continue
    S3 = np.array(segs); w = signal.windows.hann(S3.shape[-1], sym=False)
    row = []
    for c in (1, 2):
        Pw = (np.abs(np.fft.rfft((S3[:, c] - S3[:, c].mean(-1, keepdims=True)) * w, NZ)) ** 2).mean(0)
        lp = np.log(Pw + 1e-30)
        hs = [np.mean([lp[np.argmin(np.abs(fz - k * g))] for k in range(3, 13)]) for g in grid]
        row.append(grid[int(np.argmax(hs))])
    est[n] = (len(segs), row)
    pr(f'{n:16s} runs={len(segs):3d}  fr(ch2)={row[0]:.2f}  fr(ch4)={row[1]:.2f}')
v = np.array([r[1] for r in est.values()]).ravel()
pr('median', np.median(v).round(2), 'range', v.min().round(2), v.max().round(2))

# 2. the ~8.16 kHz narrow line in ch5 (and 8.9 kHz ch1): level per class x installation (student log-spectrum, z-scored input)
pr('\n== student log-spectrum mean value at selected bins, per installation (ch5 bin 836 = 8164 Hz; ch1 bin 915 = 8936 Hz; ch2 bin 91 = 889 Hz)')
for (c, b) in [(3, 836), (3, 830), (0, 915), (1, 91)]:
    pr(f'-- ch{[1,2,4,5][c]} {b * FS / L:.0f} Hz  (neighbour mean = mean of bins b-6..b-3 and b+3..b+6)')
    for n in sorted(set(inst)):
        m = inst == n; v0 = LS[m, c, b].mean(); nbm = LS[m, c][:, np.r_[b - 6:b - 2, b + 3:b + 7]].mean()
        pr(f'   {n:16s} {v0:6.2f}  peak-over-neighbours {v0 - nbm:+5.2f}')

# 3. blade-pass candidates: mean log power (raw amplitude) prominence of k*fr over neighbouring bins, healthy only, per channel
pr('\n== prominence (dB) of lines at k x 24.6 Hz over local median (+-3..6 bins), healthy windows, mean spectrum')
hann = signal.windows.hann(L, sym=False)
for c in range(4):
    S = (np.abs(np.fft.rfft((X[ft == 'healthy', c] - X[ft == 'healthy', c].mean(-1, keepdims=True)) * hann)) ** 2).mean(0)
    prom = []
    for k in range(1, 21):
        b = int(round(k * 24.6 / (FS / L))); loc = np.r_[max(b - 6, 1):max(b - 2, 2), b + 3:b + 7]
        prom.append(10 * np.log10(S[b - 1:b + 2].max() / np.median(S[loc])))
    pr(f'ch{[1,2,4,5][c]} ' + ' '.join(f'{k + 1}:{p:+.1f}' for k, p in enumerate(prom)))
out.close()
