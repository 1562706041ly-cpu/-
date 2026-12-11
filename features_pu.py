"""pu-v1 features (register_pu_v1.md section 2). Output features_pu_v1.npz: F (N, n_feat), names.
Windows whose mean speed deviates > 2 % from the nominal speed are flagged (bad_speed) and excluded from the splits
(decision written before any feature was computed; data check found 4 such windows, all in KA04 measurement 13 at 900 rpm)."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.stats import kurtosis, skew
from multiprocessing import Pool

FS = 16000.0
N = 8192
ORD = dict(BPFO=3.071, BPFI=4.929, BSF=2.036, FTF=0.384)
SOS = butter(4, [1000, 7500], btype='bandpass', fs=FS, output='sos')
FR = np.fft.rfftfreq(N, 1 / FS)
FR_E = FR


def peak(S, f0, rel):
    if f0 <= 0 or f0 >= FR[-1]:
        return 0.0
    m = (FR >= f0 * (1 - rel)) & (FR <= f0 * (1 + rel))
    return float(S[m].max()) if m.any() else 0.0


def time_feats(x):
    rms = np.sqrt(np.mean(x ** 2)); pk = np.max(np.abs(x)); ma = np.mean(np.abs(x)); sq = np.mean(np.sqrt(np.abs(x))) ** 2
    return [rms, pk, np.ptp(x), kurtosis(x, fisher=False), skew(x), pk / rms, pk / ma, pk / sq, rms / ma, np.std(x)]


def vib(x, fr):
    out = time_feats(x)
    S = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(N)))
    P = S ** 2; Pn = P / P.sum()
    c = (FR * Pn).sum(); rmsf = np.sqrt((FR ** 2 * Pn).sum()); stdf = np.sqrt(((FR - c) ** 2 * Pn).sum())
    out += [c, rmsf, stdf, kurtosis(P, fisher=False), -(Pn[Pn > 0] * np.log(Pn[Pn > 0])).sum(), P[FR < 1000].sum() / P.sum()]
    edges = np.linspace(0, 8000, 9)
    out += [P[(FR >= edges[i]) & (FR < edges[i + 1] if i < 7 else FR <= 8000)].sum() / P.sum() for i in range(8)]
    tot = np.sqrt(P.sum())
    out += [peak(S, k * fr, 0.02) / tot for k in (1, 2, 3)]
    out += [sum(peak(S, k * fr, 0.02) ** 2 for k in range(1, 11)) / P.sum()]
    env = np.abs(hilbert(sosfiltfilt(SOS, x)))
    E = np.abs(np.fft.rfft((env - env.mean()) * np.hanning(N)))
    med = np.median(E[(FR > 0) & (FR <= 500)]) + 1e-12
    for o in ('BPFO', 'BPFI', 'BSF'):
        out += [peak(E, h * ORD[o] * fr, 0.03) / med for h in (1, 2, 3)]
    out += [0.5 * (peak(E, (ORD['BPFI'] - 1) * fr, 0.03) + peak(E, (ORD['BPFI'] + 1) * fr, 0.03)) / med,
            kurtosis(env, fisher=False), peak(E, ORD['FTF'] * fr, 0.03) / med]
    return out


def cur(x, fr):
    rms = np.sqrt(np.mean(x ** 2))
    S = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(N))); P = S ** 2
    m = (FR >= 20) & (FR <= 200)
    i0 = np.where(m)[0][np.argmax(S[m])]; fe = FR[i0]; A = S[i0]
    fund = P[max(i0 - 3, 0):i0 + 4].sum()
    out = [rms, kurtosis(x, fisher=False), np.max(np.abs(x)) / rms, A / (np.sqrt(P.sum()) + 1e-12), fe / fr, 1 - fund / P.sum()]
    for df in (fr, ORD['BPFO'] * fr, ORD['BPFI'] * fr):
        out += [peak(S, fe - df, 0.02) / A, peak(S, fe + df, 0.02) / A]
    out += [P[(FR >= 2000) & (FR <= 8000)].sum() / P.sum()]
    return out


def names():
    v = ['a_rms', 'a_peak', 'a_p2p', 'a_kurt', 'a_skew', 'a_crest', 'a_impulse', 'a_clearance', 'a_shape', 'a_std',
         'b_centroid', 'b_rmsf', 'b_stdf', 'b_speckurt', 'b_specent', 'b_lowratio'] + [f'c_band{i}' for i in range(8)] + \
        ['d_o1', 'd_o2', 'd_o3', 'd_o1to10'] + [f'e_{o}_{h}' for o in ('BPFO', 'BPFI', 'BSF') for h in (1, 2, 3)] + \
        ['e_BPFI_sb', 'e_envkurt', 'e_FTF']
    cn = ['rms', 'kurt', 'crest', 'fund_ratio', 'fe_over_fr', 'nonfund_ratio', 'sb_fr_m', 'sb_fr_p', 'sb_bpfo_m', 'sb_bpfo_p',
          'sb_bpfi_m', 'sb_bpfi_p', 'hf_ratio']
    return ['vib_' + n for n in v] + [f'cur{k}_' + n for k in (1, 2) for n in cn]


def feat(args):
    x, rpm = args
    fr = rpm / 60.0
    return vib(x[0].astype(float), fr) + cur(x[1].astype(float), fr) + cur(x[2].astype(float), fr)


if __name__ == '__main__':
    z = np.load('/projects/sandbox/pu-v1/pool_pu_v1.npz')
    X, rpm, cond = z['X'], z['rpm'], z['cond']
    nom = np.where(cond == 'N15_M07_F10', 1500.0, 900.0)
    with Pool(8) as p:
        F = np.array(p.map(feat, [(X[i], rpm[i]) for i in range(len(X))], chunksize=32), float)
    nm = names()
    assert F.shape[1] == len(nm) == 66 and np.isfinite(F).all()
    np.savez('/projects/sandbox/pu-v1/features_pu_v1.npz', F=F, names=np.array(nm), bad_speed=np.abs(rpm - nom) / nom > 0.02)
    print(F.shape, 'bad_speed', int((np.abs(rpm - nom) / nom > 0.02).sum()))
