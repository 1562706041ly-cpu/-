"""a2-gear feature extraction: MCC5-THU gearbox, health + the 6 M-level faults (84 CSV files = 7 classes x 12).
The vibration columns of the M-level files have never been read before. Every step (steady segments, order
tracking, windows, 261 features) is the frozen extract_mcc5.py (imported, unchanged); only the class list differs.
Windows for the CNN: 4096 -> 2048 points (scipy.signal.decimate, FIR, zero phase = option A of mcc5-confirm),
float16, saved in parts of <= 800 windows (< 25 MB each, GitHub web upload limit).
Outputs (current folder):
  feat_m_open3000.npz            3000 rpm (source) features + meta       -> upload now
  win_m_3000_partNN.npz          3000 rpm windows                        -> upload now
  feat_m_sealed.npz              1000 + 2000 rpm features (SEALED)       -> keep locally
  win_m_{1000,2000}_partNN.npz   target windows (SEALED)                 -> keep locally
  manifest_mcc5_m.json           sha256 of everything, counts            -> upload now
Usage: python extract_mcc5_m.py <zip, or folder containing it>"""
import json, os, platform, sys, time, zipfile
import numpy as np
from scipy import signal
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extract_mcc5 as X5                     # frozen (sha256 b1cad4c6...)

FAULTS_M = ['gear_pitting_M', 'gear_wear_M', 'teeth_crack_M', 'teeth_break_M',
            'teeth_break_and_bearing_inner_M', 'teeth_break_and_bearing_outer_M']
CLASSES = ['health'] + FAULTS_M
PART = 800


def dec(W):
    return signal.decimate(np.asarray(W, np.float64), 2, ftype='fir', zero_phase=True, axis=-1).astype(np.float16)


def main():
    zp = X5.resolve(sys.argv[1])
    t0 = time.time()
    print('data zip:', zp, flush=True)
    print('checking sha256 of the zip (1-3 min) ...', flush=True)
    zsha = X5.sha256(zp)
    TEST = os.environ.get('MCC5_TEST') == '1'          # sandbox self-test with synthetic files only
    if zsha != X5.ZIP_SHA and not TEST:
        sys.exit('STOP: zip sha256 differs from Mendeley v2')
    z = zipfile.ZipFile(zp)
    todo = []
    for i in z.infolist():
        b = os.path.basename(i.filename)
        if b.startswith('._') or not b.endswith('.csv'):
            continue
        m = X5.RX.match(b)
        if not m:
            continue
        ft, lv, mode, a, bb = m.groups()
        cls = ft + (f'_{lv}' if lv else '')
        if cls in CLASSES:
            todo.append((i, cls, mode, a, bb))
    todo.sort(key=lambda x: x[0].filename)
    assert len(todo) == 84 or TEST, len(todo)
    out = {nom: dict(X=[], W=[], M=[]) for nom in X5.NOMS}
    seglog = []
    for k, (i, cls, mode, a, bb) in enumerate(todo, 1):
        ts = time.time()
        Xf, W, M, segs = X5.process_file(z, i, cls, mode, a, bb)
        for x, w, m in zip(Xf, W, M):
            out[m[5]]['X'].append(x); out[m[5]]['W'].append(w); out[m[5]]['M'].append(m)
        seglog.append(dict(file=os.path.basename(i.filename), n_windows=len(Xf),
                           segments=[{k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in s.items()} for s in segs]))
        print(f'[{k}/84] {os.path.basename(i.filename)}: {len(segs)} segments, {len(Xf)} windows, {time.time() - ts:.1f}s', flush=True)
    nm = np.array(X5.names())
    F, files = {}, []
    for nom in X5.NOMS:
        o = out[nom]
        meta = np.array(o['M'], dtype=X5.MDT)
        Xa = np.array(o['X'], np.float64).reshape(-1, 261)
        assert np.isfinite(Xa).all()
        F[nom] = (Xa, meta)
        W = np.array(o['W'], np.float16).reshape(-1, 6, X5.WREV * X5.SPR)
        for p in range(0, len(W), PART):
            fn = f'win_m_{nom}_part{p // PART:02d}.npz'
            np.savez_compressed(fn, W=dec(W[p:p + PART]), row0=p, record=meta['record'][p:p + PART],
                                rev0=meta['rev0'][p:p + PART])
            files.append(fn)
        print(f'{nom} rpm windows saved ({len(W)})', flush=True)
    np.savez_compressed('feat_m_open3000.npz', X=F[3000][0], names=nm, meta=F[3000][1])
    np.savez_compressed('feat_m_sealed.npz', X1000=F[1000][0], meta1000=F[1000][1],
                        X2000=F[2000][0], meta2000=F[2000][1], names=nm)
    files = ['feat_m_open3000.npz', 'feat_m_sealed.npz'] + files
    counts = {str(nom): {c: dict(windows=int((F[nom][1]['class_name'] == c).sum()),
                                 records=int(len(set(F[nom][1]['record'][F[nom][1]['class_name'] == c]))))
                         for c in CLASSES} for nom in X5.NOMS}
    man = dict(zip_sha256=zsha, python=sys.version.split()[0], numpy=np.__version__,
               scipy=__import__('scipy').__version__, platform=platform.platform(),
               code_sha256={f: X5.sha256(os.path.join(HERE, f)) for f in ('extract_mcc5.py', 'extract_mcc5_m.py', 'run_extract_mcc5_m.ps1')},
               outputs={f: X5.sha256(f) for f in files}, sizes_mb={f: round(os.path.getsize(f) / 2 ** 20, 1) for f in files},
               counts=counts, segments=seglog, seconds=round(time.time() - t0, 1))
    json.dump(man, open('manifest_mcc5_m.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'done in {man["seconds"]} s', flush=True)
    for nom in X5.NOMS:
        print(nom, {c: (v['windows'], v['records']) for c, v in counts[str(nom)].items()}, flush=True)


if __name__ == '__main__':
    main()
