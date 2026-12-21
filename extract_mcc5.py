"""mcc5-v1 feature extraction (register_mcc5_v1.md). Runs on the user's PC: Python 3.11 + numpy + scipy, CPU only.

Reads the MCC5-THU v2 data zip directly (no extraction). Classes: health, miss_teeth and the H level of the 6 graded
faults (96 of the 240 CSV files). Steps per file:
  1. steady segments from speed / torque (same detector as inspect_mcc5.py), merged, >= 3 s, 0.25 s trimmed at both ends;
     kept if nominal speed is 1000 / 2000 / 3000 rpm (measured within 8 %) and torque >= 0.85 x the largest steady
     torque of the file (high-load band). One kept segment = one record.
  2. order tracking: key-phase rising edges (linear sub-sample interpolation at level 2) give the input-shaft angle;
     every channel is low-pass filtered (Butterworth 8, zero phase, fc = min(102.4 f_rot,min, 5760 Hz)) and resampled
     at 256 points / input revolution.
  3. windows: 16 revolutions (4096 points), hop 8 revolutions, inside one segment; a window is dropped if its longest
     revolution is > 1.1 x its shortest (key-phase glitch).
  4. features per window (6 vibration channels x 43 + 3 = 261):
     time (raw samples of the window's time span): rms, ptp, kurtosis, skewness, crest, impulse, shape;
     order spectrum of the angle signal (Hann): energy in 24 log-spaced bands, orders 0.25-100;
     envelope order spectrum: 1-5 kHz band-pass (Butterworth 4, zero phase), |Hilbert|, low-pass and resampled as in 2,
     mean removed, Hann: energy in 12 log-spaced bands, orders 0.25-30;
     gearbox / motor rms ratio for x, y, z.
Outputs (current folder):
  feat_mcc5_open.npz        3000 + 2000 rpm features + metadata         -> upload
  feat_mcc5_sealed1000.npz  1000 rpm (sealed)                           -> keep locally, do NOT upload
  win_mcc5_{3000,2000,1000}.npz  angle-domain windows (float16) for the GPU baselines -> keep locally
  manifest_mcc5_features.json    sha256 of every output, code, zip; window / record counts -> upload
Usage: python extract_mcc5.py <zip, or folder containing it>
"""
import hashlib
import io
import json
import os
import platform
import re
import sys
import time
import zipfile

import numpy as np
from scipy import signal

FS = 12800
SPR = 256                   # angle samples per input revolution
WREV, HREV = 16, 8          # window / hop in revolutions
NOMS = (1000, 2000, 3000)
FAULTS = ['miss_teeth', 'gear_pitting_H', 'gear_wear_H', 'teeth_crack_H', 'teeth_break_H',
          'teeth_break_and_bearing_inner_H', 'teeth_break_and_bearing_outer_H']
CLASSES = ['health'] + FAULTS
VIB = ['motor_vibration_x', 'motor_vibration_y', 'motor_vibration_z',
       'gearbox_vibration_x', 'gearbox_vibration_y', 'gearbox_vibration_z']
CH = ['mx', 'my', 'mz', 'gx', 'gy', 'gz']
ORD_EDGES = np.geomspace(0.25, 100, 25)
ENV_EDGES = np.geomspace(0.25, 30, 13)
GRID = 0.25
ZIP_SHA = 'dcf7ba4b2d375c951ea57baf9bf90db4b3196982b324a13d85b187f286116b86'
RX = re.compile(r'^(.*?)(?:_([LMH]))?_(speed|torque)_circulation_(\d+(?:Nm|rpm))[-_](\d+(?:Nm|rpm))\.csv$')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ steady segments (= inspect_mcc5.py)
def rpm_grid(edges_t, n):
    g = np.arange(0, n / FS, GRID) + GRID / 2
    if len(edges_t) < 3:
        return g, np.zeros(len(g))
    per = np.diff(edges_t)
    mid = 0.5 * (edges_t[1:] + edges_t[:-1])
    rpm = np.interp(g, mid, 60.0 / per)
    near = np.searchsorted(edges_t, g)
    a = edges_t[np.clip(near - 1, 0, len(edges_t) - 1)]
    b = edges_t[np.clip(near, 0, len(edges_t) - 1)]
    rpm[np.minimum(np.abs(g - a), np.abs(b - g)) > 1.0] = 0.0
    return g, rpm


def segments(rpm, tq):
    out, i, L = [], 0, len(rpm)
    while i < L:
        j = i
        while j + 1 < L:
            r, t = rpm[i:j + 2], tq[i:j + 2]
            mr, mt = np.median(r), np.median(t)
            if mr <= 100 or np.ptp(r) > 0.025 * mr or np.max(np.abs(t - mt)) > max(0.3, 0.05 * abs(mt)):
                break
            j += 1
        if (j - i + 1) * GRID >= 2.0 and np.median(rpm[i:j + 1]) > 100:
            out.append(dict(t0=i * GRID, t1=(j + 1) * GRID, rpm=float(np.median(rpm[i:j + 1])),
                            tq=float(np.median(tq[i:j + 1]))))
            i = j + 1
        else:
            i += 1
    return out


def merge(S):
    out = []
    for s in S:
        if out and s['t0'] - out[-1]['t1'] <= 0.5 and abs(s['rpm'] - out[-1]['rpm']) <= 0.02 * s['rpm'] \
                and abs(s['tq'] - out[-1]['tq']) <= max(0.3, 0.05 * abs(s['tq'])):
            out[-1] = dict(out[-1], t1=s['t1'])
        else:
            out.append(dict(s))
    return out


def kept_segments(edges_t, tq_raw, n):
    g, rpm = rpm_grid(edges_t, n)
    m = int(round(GRID * FS))
    k = n // m
    tq = tq_raw[:k * m].reshape(k, m).mean(1)
    L = min(len(rpm), len(tq))
    S = merge(segments(rpm[:L], tq[:L]))
    S = [s for s in S if s['t1'] - s['t0'] >= 3.0]
    if not S:
        return []
    tmax = max(s['tq'] for s in S)
    out = []
    for s in S:
        nom = min(NOMS, key=lambda v: abs(v - s['rpm']))
        if abs(s['rpm'] - nom) > 0.08 * nom or s['tq'] < 0.85 * tmax:
            continue
        out.append(dict(s, nom=nom, t0=s['t0'] + 0.25, t1=s['t1'] - 0.25))
    return out


# ------------------------------------------------------------------ order tracking
def edge_times(sp):
    on = sp > 2
    i = np.where(np.diff(on.astype(np.int8)) == 1)[0]          # sp[i] <= 2 < sp[i+1]
    frac = (2.0 - sp[i]) / np.maximum(sp[i + 1] - sp[i], 1e-12)
    return (i + frac) / FS


def lowpass(x, fc):
    sos = signal.butter(8, min(fc, 0.45 * FS), 'low', fs=FS, output='sos')
    return signal.sosfiltfilt(sos, x, axis=0)


def to_angle(x, t, edges_t):
    """x: (n, c) samples at times t; returns angle samples (m, c) at revolutions j / SPR between the first and last edge,
    the revolution index of every edge used, and the time of every angle sample."""
    rev = np.arange(len(edges_t), dtype=float)
    th = np.arange(0, (len(edges_t) - 1) * SPR) / SPR
    ta = np.interp(th, rev, edges_t)
    xa = np.stack([np.interp(ta, t, x[:, c]) for c in range(x.shape[1])], 1)
    return xa, ta


def band_energy(P, freqs, edges):
    out = np.empty(len(edges) - 1)
    for b in range(len(edges) - 1):
        m = (freqs >= edges[b]) & (freqs < edges[b + 1])
        assert m.any(), (edges[b], edges[b + 1])
        out[b] = P[m].sum()
    return out


def feats_window(raw, xa, ea):
    """raw: (n, 6) time samples of the window span; xa: (4096, 6) angle signal; ea: (4096, 6) angle envelope."""
    w = np.hanning(len(xa))[:, None]
    ords = np.fft.rfftfreq(len(xa), 1.0 / SPR)                 # orders, resolution 1 / WREV
    PX = np.abs(np.fft.rfft((xa - xa.mean(0)) * w, axis=0)) ** 2
    PE = np.abs(np.fft.rfft((ea - ea.mean(0)) * w, axis=0)) ** 2
    f = []
    for c in range(6):
        x = raw[:, c] - raw[:, c].mean()
        rms = np.sqrt(np.mean(x ** 2)) + 1e-12
        ab = np.abs(x)
        f += [rms, np.ptp(x), np.mean(x ** 4) / rms ** 4, np.mean(x ** 3) / rms ** 3, ab.max() / rms,
              ab.max() / (ab.mean() + 1e-12), rms / (ab.mean() + 1e-12)]
        f += list(band_energy(PX[:, c], ords, ORD_EDGES)) + list(band_energy(PE[:, c], ords, ENV_EDGES))
    rr = [f[43 * (c + 3)] / f[43 * c] for c in range(3)]
    return f + rr


def names():
    n = []
    for c in CH:
        n += [f'{c}_{k}' for k in ('rms', 'ptp', 'kurt', 'skew', 'crest', 'impulse', 'shape')]
        n += [f'{c}_ord{b:02d}' for b in range(24)] + [f'{c}_env{b:02d}' for b in range(12)]
    return n + ['ratio_x', 'ratio_y', 'ratio_z']


def process_file(z, info, cls, mode, a, b):
    with z.open(info) as f:
        head = f.readline().decode('utf-8', 'replace').strip().lstrip('\ufeff')
    cols = [c.strip().strip('"').lower() for c in head.split(',')]
    use = [cols.index('speed'), cols.index('torque')] + [cols.index(v) for v in VIB]
    with z.open(info) as f:
        A = np.loadtxt(io.TextIOWrapper(f, 'utf-8'), delimiter=',', skiprows=1, usecols=use, dtype=np.float64)
    n = len(A)
    et = edge_times(A[:, 0])
    segs = kept_segments(et, A[:, 1], n)
    t_all = np.arange(n) / FS
    X, W, M = [], [], []
    base = os.path.splitext(os.path.basename(info.filename))[0]
    for si, s in enumerate(segs):
        e = et[(et >= s['t0']) & (et <= s['t1'])]
        if len(e) < WREV + 2:
            continue
        i0, i1 = int(np.floor(e[0] * FS)) - 1, int(np.ceil(e[-1] * FS)) + 2
        lo, hi = max(0, i0 - FS), min(n, i1 + FS)                # 1 s margin for the zero-phase filters
        per = np.diff(e)
        fc = 102.4 / per.max()                                     # 0.8 x angle Nyquist at the slowest revolution
        v = A[lo:hi, 2:]
        vl = lowpass(v, fc)
        sos_bp = signal.butter(4, [1000, 5000], 'bandpass', fs=FS, output='sos')
        env = np.abs(signal.hilbert(signal.sosfiltfilt(sos_bp, v, axis=0), axis=0))
        envl = lowpass(env, fc)
        t = t_all[lo:hi]
        xa, ta = to_angle(vl, t, e)
        ea, _ = to_angle(envl, t, e)
        nrev = len(e) - 1
        for w0 in range(0, nrev - WREV + 1, HREV):
            p = per[w0:w0 + WREV]
            if p.max() > 1.1 * p.min():
                continue
            j0, j1 = w0 * SPR, (w0 + WREV) * SPR
            r0, r1 = int(np.floor(e[w0] * FS)), int(np.ceil(e[w0 + WREV] * FS))
            X.append(feats_window(A[r0:r1, 2:], xa[j0:j1], ea[j0:j1]))
            W.append(xa[j0:j1].T.astype(np.float16))
            M.append((cls, cls.split('_')[-1] if cls[-2:] in ('_H',) else '-', base, mode, f'{base}#s{si}', s['nom'],
                      60.0 / p.mean(), s['tq'], w0, float(e[w0])))
    return X, W, M, segs


MDT = [('class_name', 'U40'), ('severity', 'U2'), ('file', 'U80'), ('mode', 'U8'), ('record', 'U90'), ('nominal_rpm', 'i4'),
       ('rpm', 'f8'), ('torque', 'f8'), ('rev0', 'i4'), ('t_start', 'f8')]


def resolve(path):
    if os.path.isdir(path):
        zs = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith('.zip')]
        cand = [p for p in zs if os.path.getsize(p) == 6912316031]
        if not cand:
            sys.exit(f'the data zip (6912316031 bytes) was not found in {path}')
        return cand[0]
    return path


def main():
    zp = resolve(sys.argv[1])
    t0 = time.time()
    print('data zip:', zp, flush=True)
    print('checking sha256 of the zip (1-3 min) ...', flush=True)
    zsha = sha256(zp)
    TEST = os.environ.get('MCC5_TEST') == '1'          # sandbox self-test with synthetic files only
    if zsha != ZIP_SHA and not TEST:
        sys.exit('STOP: zip sha256 differs from Mendeley v2')
    z = zipfile.ZipFile(zp)
    todo = []
    for i in z.infolist():
        b = os.path.basename(i.filename)
        if b.startswith('._') or not b.endswith('.csv'):
            continue
        m = RX.match(b)
        if not m:
            continue
        ft, lv, mode, a, bb = m.groups()
        cls = ft + (f'_{lv}' if lv else '')
        if cls in CLASSES:
            todo.append((i, cls, mode, a, bb))
    todo.sort(key=lambda x: x[0].filename)
    assert len(todo) == 96 or TEST, len(todo)
    out = {nom: dict(X=[], W=[], M=[]) for nom in NOMS}
    seglog = []
    for k, (i, cls, mode, a, bb) in enumerate(todo, 1):
        ts = time.time()
        X, W, M, segs = process_file(z, i, cls, mode, a, bb)
        for x, w, m in zip(X, W, M):
            out[m[5]]['X'].append(x); out[m[5]]['W'].append(w); out[m[5]]['M'].append(m)
        seglog.append(dict(file=os.path.basename(i.filename), segments=[{k2: (round(v, 3) if isinstance(v, float) else v)
                                                                         for k2, v in s.items()} for s in segs],
                           n_windows=len(X)))
        print(f'[{k}/96] {os.path.basename(i.filename)}: {len(segs)} segments, {len(X)} windows, {time.time() - ts:.1f}s',
              flush=True)
    nm = np.array(names())
    files = {}
    for nom in NOMS:
        o = out[nom]
        meta = np.array(o['M'], dtype=MDT)
        Xf = np.array(o['X'], np.float64).reshape(-1, 261)
        assert Xf.shape[1] == 261 and np.isfinite(Xf).all()
        if nom == 1000:
            np.savez_compressed('feat_mcc5_sealed1000.npz', X=Xf, names=nm, meta=meta)
        np.savez_compressed(f'win_mcc5_{nom}.npz', W=np.array(o['W'], np.float16).reshape(-1, 6, WREV * SPR), meta=meta)
        files[nom] = (Xf, meta)
    Xo = np.concatenate([files[3000][0], files[2000][0]])
    Mo = np.concatenate([files[3000][1], files[2000][1]])
    np.savez_compressed('feat_mcc5_open.npz', X=Xo, names=nm, meta=Mo)
    counts = {str(nom): {c: dict(windows=int((files[nom][1]['class_name'] == c).sum()),
                                 records=int(len(set(files[nom][1]['record'][files[nom][1]['class_name'] == c]))))
                         for c in CLASSES} for nom in NOMS}
    here = os.path.dirname(os.path.abspath(__file__))
    man = dict(zip_sha256=zsha, python=sys.version.split()[0], numpy=np.__version__,
               scipy=__import__('scipy').__version__, platform=platform.platform(),
               code_sha256={f: sha256(os.path.join(here, f)) for f in ('extract_mcc5.py', 'run_extract_mcc5.ps1')},
               outputs={f: sha256(f) for f in ['feat_mcc5_open.npz', 'feat_mcc5_sealed1000.npz',
                                                'win_mcc5_3000.npz', 'win_mcc5_2000.npz', 'win_mcc5_1000.npz']},
               counts=counts, segments=seglog, seconds=round(time.time() - t0, 1))
    json.dump(man, open('manifest_mcc5_features.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'done in {man["seconds"]} s', flush=True)
    for nom in NOMS:
        print(nom, {c: (v['windows'], v['records']) for c, v in counts[str(nom)].items()}, flush=True)


if __name__ == '__main__':
    main()
