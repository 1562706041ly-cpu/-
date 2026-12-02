# EXPLORATORY (rescreen). Fixed, generic handcrafted feature set computed from the RAW windows (X_train / X_val).
# The set is fixed in advance and NOT selected by impeller separability (the handfeat 295-feature set and its
# subsets are not reused). Per channel (ch 1, 2, 4, 5), 12 features -> 48 in total:
#   time domain (window mean removed): log10 RMS, kurtosis (Pearson, normal = 3), skewness, crest factor (max|x| / RMS),
#   log10 peak-to-peak;
#   spectrum (periodic Hann window, |rfft|^2, fs = 20 kHz, 2048 points, 9.77 Hz bins): log10 of the mean power in 7
#   fixed octave bands  [10,156) [156,312) [312,625) [625,1250) [1250,2500) [2500,5000) [5000,10000] Hz (DC bin excluded).
# Row order matches the E0' feature files: F_src = X_train rows, F_ad = X_val[val_part==0], F_ev = X_val[val_part==1].
# usage: python hc_feats.py   -> ../feats/HC_<split>.npz
import os
import numpy as np
from scipy import stats

here = os.path.dirname(os.path.abspath(__file__))
SPLITS = ['C1_f1', 'C1_f3', 'C2_f1', 'C2_f3', 'C3_f1', 'C3_f3']
FS, L = 20000.0, 2048
EDGES = [10, 156.25, 312.5, 625, 1250, 2500, 5000, 10000.1]
CH = [1, 2, 4, 5]


def names():
    out = []
    for c in CH:
        out += [f'ch{c}_logRMS', f'ch{c}_kurt', f'ch{c}_skew', f'ch{c}_crest', f'ch{c}_logP2P']
        out += [f'ch{c}_logE_{int(EDGES[i])}-{int(EDGES[i + 1])}' for i in range(7)]
    return out


def feats(X):
    X = np.asarray(X, np.float64)
    X = X - X.mean(-1, keepdims=True)
    rms = np.sqrt((X ** 2).mean(-1)) + 1e-12
    kurt = stats.kurtosis(X, axis=-1, fisher=False)
    skew = stats.skew(X, axis=-1)
    crest = np.abs(X).max(-1) / rms
    p2p = X.max(-1) - X.min(-1) + 1e-12
    w = np.hanning(L + 1)[:-1]
    P = np.abs(np.fft.rfft(X * w, axis=-1)) ** 2
    f = np.fft.rfftfreq(L, 1 / FS)
    bands = [np.log10(P[..., (f >= EDGES[i]) & (f < EDGES[i + 1])].mean(-1) + 1e-20) for i in range(7)]
    per_ch = np.stack([np.log10(rms), kurt, skew, crest, np.log10(p2p)] + bands, -1)   # (N, C, 12)
    return per_ch.reshape(len(X), -1).astype(np.float32)


if __name__ == '__main__':
    os.makedirs(f'{here}/../feats', exist_ok=True)
    for s in SPLITS:
        c, k = s.split('_f')
        z = np.load(f'/projects/sandbox/data-v2-work/out_v2/motor2_100_ch1245_{c}_fold{k}.npz')
        vp = z['val_part'].astype(int)
        H_src, H_val = feats(z['X_train']), feats(z['X_val'])
        np.savez_compressed(f'{here}/../feats/HC_{s}.npz', H_src=H_src, H_ad=H_val[vp == 0], H_ev=H_val[vp == 1],
                            y_src=z['y_train'], y_ad=z['y_val'][vp == 0], y_ev=z['y_val'][vp == 1],
                            rec_src=z['train_recording'], inst_src=z['train_installation'],
                            rec_ad=z['val_recording'][vp == 0], rec_ev=z['val_recording'][vp == 1],
                            names=np.array(names()), class_names=z['class_names'])
        print(s, H_src.shape, H_val.shape, 'finite', np.isfinite(H_src).all() and np.isfinite(H_val).all())
