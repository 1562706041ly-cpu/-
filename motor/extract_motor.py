"""ac-motor feature extraction (register_ac_motor.md, section 4). Sandbox, CPU.

Reads 'MCC5-THU Motor_torque_circulation.zip' straight from Hugging Face by HTTP range reads (rzip.py), file by file.
Classes: health + 7 single high-level faults (48 CSV files: 8 classes x 2 torque tags x 3 speeds).
Steps per file (columns: 0 time, 1 key phase, 2 torque, 3-5 motor vibration X/Y/Z, 6-8 current, no header):
  1. records = torque plateaus on a 0.25 s grid of |torque| (= inspect_motor.py): consecutive grid values within
     max(0.005, 4 %) of the running median, >= 5 s; kept if |torque| >= 0.5 x the file's largest plateau torque and
     >= 0.1 (files without load cycle have none), and the median speed is within 8 % of the nominal speed;
     0.25 s trimmed at both ends. One kept plateau = one record.
  2. order tracking, windows and features exactly as the frozen extract_mcc5.py (functions copied unchanged), but with
     the 3 motor vibration channels only: 3 x 43 = 129 features; no gearbox / motor ratio.
Outputs (folder motor/features):
  feat_motor_open.npz      2000 rpm (source) features + metadata
  feat_motor_sealed.npz    1000 + 3000 rpm (sealed: only sha256 and window / record counts are looked at)
  win_motor_{1000,2000,3000}.npz  angle-domain windows (3 x 4096, float16) for the CNN of direction A
  manifest_motor_features.json   sha256 of code and outputs, counts, kept plateaus per file
"""
import hashlib, io, json, os, re, sys, time
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, '/projects/sandbox/mcc5/extract')
import extract_mcc5 as X5          # frozen helpers: edge_times, lowpass, to_angle, band_energy (read-only import)
from scipy import signal
import rzip

FS, SPR, WREV, HREV = X5.FS, X5.SPR, X5.WREV, X5.HREV
NOMS = (1000, 2000, 3000)
CLASSES = ['health', 'bearing_inner_H', 'bearing_outer_H', 'bearing_ball_H', 'broken_bar', 'bend',
           'static_eccentricity_H', 'winding_H']
CH = ['mx', 'my', 'mz']
RX = re.compile(r'^(.*)_torque_circulation_(\d+)Nm_(\d+)rpm(?:_(\d+)d?)?\.csv$')
ZIP = 'MCC5-THU Motor_torque_circulation.zip'
OUT = os.path.join(HERE, 'features')
GRID = 0.25


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def plateaus(t, r, minlen=20):
    out, i, L = [], 0, len(t)
    while i < L:
        j = i
        while j + 1 < L and abs(t[j + 1] - np.median(t[i:j + 2])) <= max(0.005, 0.04 * abs(np.median(t[i:j + 2]))):
            j += 1
        if j - i + 1 >= minlen:
            out.append(dict(t0=i * GRID, t1=(j + 1) * GRID, tq=float(np.median(t[i:j + 1])),
                            rpm=float(np.median(r[i:j + 1]))))
        i = j + 1
    return out


def kept(et, tq_raw, n, nom):
    g = np.arange(0, n / FS, GRID)
    per = np.diff(et); mid = 0.5 * (et[1:] + et[:-1])
    r = np.interp(g + GRID / 2, mid, 60.0 / per)
    m = int(GRID * FS); k = n // m
    t = np.abs(tq_raw[:k * m]).reshape(k, m).mean(1)
    L = min(len(g), k)
    P = plateaus(t[:L], r[:L])
    if not P:
        return [], P
    tmax = max(p['tq'] for p in P)
    K = [dict(p, nom=nom, t0=p['t0'] + 0.25, t1=p['t1'] - 0.25) for p in P
         if p['tq'] >= 0.5 * tmax and p['tq'] >= 0.1 and abs(p['rpm'] - nom) <= 0.08 * nom]
    return K, P


def feats_window(raw, xa, ea):
    w = np.hanning(len(xa))[:, None]
    ords = np.fft.rfftfreq(len(xa), 1.0 / SPR)
    PX = np.abs(np.fft.rfft((xa - xa.mean(0)) * w, axis=0)) ** 2
    PE = np.abs(np.fft.rfft((ea - ea.mean(0)) * w, axis=0)) ** 2
    f = []
    for c in range(3):
        x = raw[:, c] - raw[:, c].mean()
        rms = np.sqrt(np.mean(x ** 2)) + 1e-12
        ab = np.abs(x)
        f += [rms, np.ptp(x), np.mean(x ** 4) / rms ** 4, np.mean(x ** 3) / rms ** 3, ab.max() / rms,
              ab.max() / (ab.mean() + 1e-12), rms / (ab.mean() + 1e-12)]
        f += list(X5.band_energy(PX[:, c], ords, X5.ORD_EDGES)) + list(X5.band_energy(PE[:, c], ords, X5.ENV_EDGES))
    return f


def names():
    n = []
    for c in CH:
        n += [f'{c}_{k}' for k in ('rms', 'ptp', 'kurt', 'skew', 'crest', 'impulse', 'shape')]
        n += [f'{c}_ord{b:02d}' for b in range(24)] + [f'{c}_env{b:02d}' for b in range(12)]
    return n


def process(raw_bytes, cls, tag, nom, base):
    A = np.loadtxt(io.BytesIO(raw_bytes), delimiter=',', usecols=(1, 2, 3, 4, 5), dtype=np.float64)
    n = len(A)
    et = X5.edge_times(A[:, 0])
    segs, P = kept(et, A[:, 1], n, nom)
    t_all = np.arange(n) / FS
    Xf, W, M = [], [], []
    for si, s in enumerate(segs):
        e = et[(et >= s['t0']) & (et <= s['t1'])]
        if len(e) < WREV + 2:
            continue
        i0, i1 = int(np.floor(e[0] * FS)) - 1, int(np.ceil(e[-1] * FS)) + 2
        lo, hi = max(0, i0 - FS), min(n, i1 + FS)
        per = np.diff(e)
        fc = 102.4 / per.max()
        v = A[lo:hi, 2:]
        vl = X5.lowpass(v, fc)
        sos_bp = signal.butter(4, [1000, 5000], 'bandpass', fs=FS, output='sos')
        env = np.abs(signal.hilbert(signal.sosfiltfilt(sos_bp, v, axis=0), axis=0))
        envl = X5.lowpass(env, fc)
        t = t_all[lo:hi]
        xa, _ = X5.to_angle(vl, t, e)
        ea, _ = X5.to_angle(envl, t, e)
        for w0 in range(0, len(e) - 1 - WREV + 1, HREV):
            p = per[w0:w0 + WREV]
            if p.max() > 1.1 * p.min():
                continue
            j0, j1 = w0 * SPR, (w0 + WREV) * SPR
            r0, r1 = int(np.floor(e[w0] * FS)), int(np.ceil(e[w0 + WREV] * FS))
            Xf.append(feats_window(A[r0:r1, 2:], xa[j0:j1], ea[j0:j1]))
            W.append(xa[j0:j1].T.astype(np.float16))
            M.append((cls, base, tag, f'{base}#p{si}', nom, 60.0 / p.mean(), s['tq'], w0, float(e[w0])))
    return Xf, W, M, segs, P


MDT = [('class_name', 'U40'), ('file', 'U90'), ('torque_tag', 'i4'), ('record', 'U96'), ('nominal_rpm', 'i4'),
       ('rpm', 'f8'), ('torque', 'f8'), ('rev0', 'i4'), ('t_start', 'f8')]


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    z = rzip.open_zip(ZIP)
    todo = []
    for i in z.infolist():
        b = i.filename.split('/')[-1]
        if b.startswith('._') or not b.endswith('.csv'):
            continue
        m = RX.match(b)
        if m and m.group(1) in CLASSES:
            todo.append((i, m.group(1), int(m.group(2)), int(m.group(3))))
    todo.sort(key=lambda x: x[0].filename)
    assert len(todo) == 48, len(todo)
    out = {nom: dict(X=[], W=[], M=[]) for nom in NOMS}
    log = []
    for k, (i, cls, tag, nom) in enumerate(todo, 1):
        ts = time.time()
        base = os.path.splitext(i.filename.split('/')[-1])[0]
        cp = f'{OUT}/cache/{base}.npz'
        if os.path.exists(cp):                    # resumable: per-file results cached (same numbers)
            c = np.load(cp, allow_pickle=True)
            Xf, W, M = list(c['X']), list(c['W']), [tuple(m) for m in c['M'].tolist()]
            segs, P = json.loads(str(c['segs'])), json.loads(str(c['P']))
        else:
            Xf, W, M, segs, P = process(z.read(i.filename), cls, tag, nom, base)
            os.makedirs(f'{OUT}/cache', exist_ok=True)
            np.savez(cp + '.tmp.npz', X=np.array(Xf, np.float64).reshape(-1, 129),
                     W=np.array(W, np.float16).reshape(-1, 3, WREV * SPR), M=np.array(M, dtype=MDT),
                     segs=json.dumps(segs), P=json.dumps(P))
            os.replace(cp + '.tmp.npz', cp)
        out[nom]['X'] += Xf; out[nom]['W'] += W; out[nom]['M'] += M
        log.append(dict(file=base, kept=[{a: round(b, 3) if isinstance(b, float) else b for a, b in s.items()} for s in segs],
                        all_plateaus=[{a: round(b, 3) for a, b in s.items()} for s in P], n_windows=len(Xf)))
        print(f'[{k}/48] {base}: {len(segs)} records, {len(Xf)} windows, {time.time() - ts:.1f}s', flush=True)
    nm = np.array(names())
    F = {}
    for nom in NOMS:
        o = out[nom]
        meta = np.array(o['M'], dtype=MDT)
        Xa = np.array(o['X'], np.float64).reshape(-1, 129)
        assert np.isfinite(Xa).all()
        np.savez_compressed(f'{OUT}/win_motor_{nom}.npz', W=np.array(o['W'], np.float16).reshape(-1, 3, WREV * SPR), meta=meta)
        F[nom] = (Xa, meta)
    np.savez_compressed(f'{OUT}/feat_motor_open.npz', X=F[2000][0], names=nm, meta=F[2000][1])
    np.savez_compressed(f'{OUT}/feat_motor_sealed.npz', X1000=F[1000][0], meta1000=F[1000][1],
                        X3000=F[3000][0], meta3000=F[3000][1], names=nm)
    counts = {str(nom): {c: dict(windows=int((F[nom][1]['class_name'] == c).sum()),
                                 records=int(len(set(F[nom][1]['record'][F[nom][1]['class_name'] == c]))))
                         for c in CLASSES} for nom in NOMS}
    files = ['feat_motor_open.npz', 'feat_motor_sealed.npz'] + [f'win_motor_{n}.npz' for n in NOMS]
    man = dict(source=f'huggingface Samlzy/MCC5-THU-Motor/{ZIP}', python=sys.version.split()[0], numpy=np.__version__,
               scipy=__import__('scipy').__version__,
               code_sha256={f: sha256(p) for f, p in (('extract_motor.py', __file__), ('rzip.py', f'{HERE}/rzip.py'),
                                                      ('extract_mcc5.py', X5.__file__))},
               outputs={f: sha256(f'{OUT}/{f}') for f in files}, counts=counts, files=log,
               seconds=round(time.time() - t0, 1))
    json.dump(man, open(f'{OUT}/manifest_motor_features.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('done', man['seconds'], 's')
    for nom in NOMS:
        print(nom, {c: (v['windows'], v['records']) for c, v in counts[str(nom)].items()})


if __name__ == '__main__':
    main()
