"""hust-v1 feature extraction (register_hust.md sections 3-4). Sandbox, CPU.
Input: raw/Type{1..8}_{20,40,70}.csv (sha256 checked against raw_manifest.json); 4 columns Channel1-4, 262144 rows, 25.6 kHz.
Per file: 127 windows of 4 x 2048 (no overlap); record = block of 16 consecutive windows (8 blocks).
Features per window and channel (43): time 7; power spectrum (Hann) energy in 24 log bands 20 Hz - 10 kHz;
envelope spectrum (1-10 kHz band-pass Butterworth 4 zero phase on the whole file, |Hilbert|, then per window mean
removed, Hann) energy in 12 log bands 5 Hz - 1 kHz. A band without a bin takes its nearest bin. 4 x 43 = 172.
Outputs (features/): feat_hust_open.npz (40 Hz), feat_hust_sealed.npz (20 + 70 Hz, not opened),
win_hust_{20,40,70}.npz (float16 raw windows), manifest_hust.json (sha256, window / record counts only)."""
import hashlib, json, os, sys, time
import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
FS, WL, NWIN, NBLK = 25600, 2048, 127, 8     # files have 262143 data rows -> 127 full windows
TYPES = {1: 'health', 2: 'motor_mech', 3: 'lbearing_outer', 4: 'shaft_crack', 5: 'rbearing_inner', 6: 'housing_warp',
         7: 'pulley_ecc', 8: 'gear_missing'}
SPEEDS = (20, 40, 70)
P_EDGES = np.geomspace(20, 10000, 25)
E_EDGES = np.geomspace(5, 1000, 13)
CH = ['c1', 'c2', 'c3', 'c4']


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def band_matrix(freqs, edges):
    W = np.zeros((len(freqs), len(edges) - 1))
    for j, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        m = (freqs >= a) & (freqs < b)
        if m.any():
            W[m, j] = 1.0
        else:
            W[np.argmin(np.abs(freqs - 0.5 * (a + b))), j] = 1.0
    return W


FREQ = np.fft.rfftfreq(WL, 1 / FS)
BP, BE = band_matrix(FREQ, P_EDGES), band_matrix(FREQ, E_EDGES)
HANN = np.hanning(WL)


def feats(x, e):
    """x, e: (4, 2048) raw window and envelope window -> 172 features."""
    f = []
    for c in range(4):
        v = x[c] - x[c].mean()
        rms = np.sqrt(np.mean(v ** 2)) + 1e-12
        ab = np.abs(v)
        f += [rms, np.ptp(v), np.mean(v ** 4) / rms ** 4, np.mean(v ** 3) / rms ** 3, ab.max() / rms,
              ab.max() / (ab.mean() + 1e-12), rms / (ab.mean() + 1e-12)]
        P = np.abs(np.fft.rfft(v * HANN)) ** 2
        Pe = np.abs(np.fft.rfft((e[c] - e[c].mean()) * HANN)) ** 2
        f += list(P @ BP) + list(Pe @ BE)
    return f


def names():
    n = []
    for c in CH:
        n += [f'{c}_{k}' for k in ('rms', 'ptp', 'kurt', 'skew', 'crest', 'impulse', 'shape')]
        n += [f'{c}_psd{b:02d}' for b in range(24)] + [f'{c}_env{b:02d}' for b in range(12)]
    return n


MDT = [('class_name', 'U20'), ('type', 'i4'), ('speed_hz', 'i4'), ('record', 'U32'), ('block', 'i4'), ('win', 'i4')]


def main():
    t0 = time.time()
    man = json.load(open(f'{HERE}/raw_manifest.json'))
    os.makedirs(f'{HERE}/features', exist_ok=True)
    sos = signal.butter(4, [1000, 10000], 'bandpass', fs=FS, output='sos')
    out = {s: dict(X=[], W=[], M=[]) for s in SPEEDS}
    for t, cls in TYPES.items():
        for s in SPEEDS:
            fn = f'Type{t}_{s}.csv'
            p = f'{HERE}/raw/{fn}'
            assert sha(p) == man[fn]['sha256'], fn
            A = np.loadtxt(p, delimiter=',', skiprows=1)
            assert A.shape[1] == 4 and A.shape[0] >= NWIN * WL, (fn, A.shape)
            env = np.abs(signal.hilbert(signal.sosfiltfilt(sos, A, axis=0), axis=0))
            for w in range(NWIN):
                x, e = A[w * WL:(w + 1) * WL].T, env[w * WL:(w + 1) * WL].T
                b = w // 16                          # 8 blocks of 16 windows, the last has 15
                out[s]['X'].append(feats(x, e)); out[s]['W'].append(x.astype(np.float16))
                out[s]['M'].append((cls, t, s, f'Type{t}_{s}#b{b}', b, w))
            print(f'{fn}: {NWIN} windows', flush=True)
    nm = np.array(names())
    files = {}
    for s in SPEEDS:
        X = np.array(out[s]['X'], np.float64); assert np.isfinite(X).all()
        M = np.array(out[s]['M'], dtype=MDT)
        np.savez_compressed(f'{HERE}/features/win_hust_{s}.npz', W=np.array(out[s]['W']), meta=M)
        files[s] = (X, M)
    np.savez_compressed(f'{HERE}/features/feat_hust_open.npz', X=files[40][0], meta=files[40][1], names=nm)
    np.savez_compressed(f'{HERE}/features/feat_hust_sealed.npz', X20=files[20][0], meta20=files[20][1],
                        X70=files[70][0], meta70=files[70][1], names=nm)
    outs = ['feat_hust_open.npz', 'feat_hust_sealed.npz'] + [f'win_hust_{s}.npz' for s in SPEEDS]
    m = dict(code_sha256=sha(__file__), raw_manifest_sha256=sha(f'{HERE}/raw_manifest.json'),
             outputs={f: sha(f'{HERE}/features/{f}') for f in outs},
             counts={str(s): {c: int((files[s][1]['class_name'] == c).sum()) for c in TYPES.values()} for s in SPEEDS},
             seconds=round(time.time() - t0, 1))
    json.dump(m, open(f'{HERE}/features/manifest_hust.json', 'w'), indent=1)
    print('done', m['seconds'], 's', m['counts'])


if __name__ == '__main__':
    main()
