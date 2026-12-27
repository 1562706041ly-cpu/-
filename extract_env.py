"""p3 view extraction. Re-runs the frozen hand-feature pipelines (imported helpers, unchanged) only to also keep the
envelope signal that the hand features were computed from; checks that the recomputed hand features are bit-equal
to the stored ones and that the vibration windows equal the stored pool windows, then maps envelope windows to pool
rows. No sealed file is read: gearbox H level skips every *1000rpm* file (1000 rpm is sealed for gearH)."""
import io, os, sys, json, time, hashlib
import numpy as np
from scipy import signal
sys.dont_write_bytecode = True
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), '/projects/sandbox/mcc5/extract', '/projects/sandbox/motor']
OUT = '/projects/sandbox/p3/views'
os.makedirs(OUT, exist_ok=True)

def dec16(W16):       # = extract_mcc5_m.dec / data_motor._dec followed by float16 (pool layout)
    return signal.decimate(np.asarray(W16, np.float64), 2, ftype='fir', zero_phase=True, axis=-1).astype(np.float16)

def dec16m(W16):  # = data_motor._dec (float64 -> float32 array) then float16, as build_ab_data did for the motor pool
    return signal.decimate(np.asarray(W16, np.float64), 2, ftype='fir', zero_phase=True, axis=-1).astype(np.float32).astype(np.float16)

def hkey(a): return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()

# ------------------------------------------------------------------ gearbox (MCC5-THU v2)
def gear_file(z, info, cls, mode, a, b, X5):
    """= extract_mcc5.process_file (lines 187-227), additionally returning the envelope angle windows ea."""
    with z.open(info) as f:
        head = f.readline().decode('utf-8', 'replace').strip().lstrip('\ufeff')
    cols = [c.strip().strip('"').lower() for c in head.split(',')]
    use = [cols.index('speed'), cols.index('torque')] + [cols.index(v) for v in X5.VIB]
    with z.open(info) as f:
        A = np.loadtxt(io.TextIOWrapper(f, 'utf-8'), delimiter=',', skiprows=1, usecols=use, dtype=np.float64)
    n = len(A); FS, SPR, WREV, HREV = X5.FS, X5.SPR, X5.WREV, X5.HREV
    et = X5.edge_times(A[:, 0]); segs = X5.kept_segments(et, A[:, 1], n); t_all = np.arange(n) / FS
    X, W, E, M = [], [], [], []
    base = os.path.splitext(os.path.basename(info.filename))[0]
    for si, s in enumerate(segs):
        e = et[(et >= s['t0']) & (et <= s['t1'])]
        if len(e) < WREV + 2: continue
        i0, i1 = int(np.floor(e[0] * FS)) - 1, int(np.ceil(e[-1] * FS)) + 2
        lo, hi = max(0, i0 - FS), min(n, i1 + FS)
        per = np.diff(e); fc = 102.4 / per.max(); v = A[lo:hi, 2:]
        vl = X5.lowpass(v, fc)
        sos_bp = signal.butter(4, [1000, 5000], 'bandpass', fs=FS, output='sos')
        env = np.abs(signal.hilbert(signal.sosfiltfilt(sos_bp, v, axis=0), axis=0))
        envl = X5.lowpass(env, fc); t = t_all[lo:hi]
        xa, ta = X5.to_angle(vl, t, e); ea, _ = X5.to_angle(envl, t, e)
        for w0 in range(0, len(e) - 1 - WREV + 1, HREV):
            p = per[w0:w0 + WREV]
            if p.max() > 1.1 * p.min(): continue
            j0, j1 = w0 * SPR, (w0 + WREV) * SPR
            r0, r1 = int(np.floor(e[w0] * FS)), int(np.ceil(e[w0 + WREV] * FS))
            X.append(X5.feats_window(A[r0:r1, 2:], xa[j0:j1], ea[j0:j1]))
            W.append(xa[j0:j1].T.astype(np.float16)); E.append(ea[j0:j1].T.astype(np.float16))
            M.append((cls, cls.split('_')[-1] if cls[-2:] in ('_H',) else '-', base, mode, f'{base}#s{si}', s['nom'],
                      60.0 / p.mean(), s['tq'], w0, float(e[w0])))
    return X, W, E, M

def gear_job(a):
    fn, rest = a
    import extract_mcc5 as X5, rz
    z = rz.open_gear(); info = z.getinfo(fn); ts = time.time()
    X, W, E, M = gear_file(z, info, *rest, X5)
    CD = '/projects/sandbox/p3/ext/cache_gear'; b = os.path.basename(fn)
    np.savez(f'{CD}/{b}.tmp.npz', X=np.array(X, np.float64).reshape(-1, 261), W=np.array(W, np.float16).reshape(-1, 6, X5.WREV * X5.SPR),
             E=np.array(E, np.float16).reshape(-1, 6, X5.WREV * X5.SPR), M=np.array(M, dtype=X5.MDT))
    os.replace(f'{CD}/{b}.tmp.npz', f'{CD}/{b}.npz')
    return f'gear {b} {len(X)} {time.time() - ts:.1f}s'

def gear():
    import extract_mcc5 as X5, rz
    sys.path.insert(0, '/projects/sandbox/mcc5/extract_m'); import extract_mcc5_m as XM
    z = rz.open_gear()
    files = {}
    for i in z.infolist():
        b = os.path.basename(i.filename)
        if b.startswith('._') or not b.endswith('.csv'): continue
        m = X5.RX.match(b)
        if not m: continue
        ft, lv, mode, a, bb = m.groups(); cls = ft + (f'_{lv}' if lv else '')
        files[i.filename] = (i, cls, mode, a, bb)
    need = sorted(fn for fn, v in files.items() if v[1] in XM.CLASSES or (v[1] in X5.CLASSES and '1000rpm' not in os.path.basename(fn)))
    CD = '/projects/sandbox/p3/ext/cache_gear'; os.makedirs(CD, exist_ok=True)
    todo = [fn for fn in need if not os.path.exists(f'{CD}/{os.path.basename(fn)}.npz')]
    print('gear files needed', len(need), 'to do', len(todo), flush=True)
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(gear_job, [(fn, files[fn][1:]) for fn in todo]): print(r, flush=True)
    def run(fn):
        c = np.load(f'{CD}/{os.path.basename(fn)}.npz', allow_pickle=True)
        return list(c['X']), list(c['W']), list(c['E']), [tuple(m) for m in c['M'].tolist()]
    res = {}
    for level, classes, skip in (('M', XM.CLASSES, None), ('H', X5.CLASSES, '1000rpm')):
        todo = sorted(fn for fn, v in files.items() if v[1] in classes and not (skip and skip in os.path.basename(fn)))
        out = {nom: dict(X=[], W=[], E=[], M=[]) for nom in X5.NOMS}
        for fn in todo:
            X, W, E, M = run(fn)
            for x, w, e_, m in zip(X, W, E, M):
                o = out[m[5]]; o['X'].append(x); o['W'].append(w); o['E'].append(e_); o['M'].append(m)
        res[level] = out
    # ---- checks + pool mapping
    rep = {}
    # gearbox M: features vs feat_m_*, windows vs win_m parts, pool rows of ab_gearm
    FM = '/projects/sandbox/mcc5/features_m'
    zo, zs = np.load(f'{FM}/feat_m_open3000.npz'), np.load(f'{FM}/feat_m_sealed.npz')
    ref = {3000: zo['X'], 1000: zs['X1000'], 2000: zs['X2000']}
    pool = np.load('/projects/sandbox/r1/data/ab_gearm.npz')['W']
    pk = {hkey(pool[r]): r for r in range(len(pool))}; assert len(pk) == len(pool)
    Ep = np.zeros(pool.shape, np.float16); hit = np.zeros(len(pool), bool)
    for nom in X5.NOMS:
        o = res['M'][nom]; X = np.array(o['X'], np.float64)
        rep[f'gearM_{nom}_features_bit_equal'] = bool(X.shape == ref[nom].shape and np.array_equal(X, ref[nom]))
        Wd = dec16(np.array(o['W'])); Ed = dec16(np.array(o['E']))
        for k in range(len(Wd)):
            r = pk.get(hkey(Wd[k]))
            if r is not None: Ep[r] = Ed[k]; hit[r] = True
    rep['gearM_pool_rows_mapped'] = f'{int(hit.sum())}/{len(pool)}'
    np.savez_compressed(f'{OUT}/env_gearm.npz', E=Ep, mapped=hit)
    # gearbox H: features vs feat_mcc5_open (3000 then 2000); no stored windows -> keep own windows
    zo = np.load('/projects/sandbox/mcc5/features/feat_mcc5_open.npz', allow_pickle=True)
    o3, o2 = res['H'][3000], res['H'][2000]
    X = np.concatenate([np.array(o3['X'], np.float64), np.array(o2['X'], np.float64)])
    M = np.concatenate([np.array(o3['M'], dtype=X5.MDT), np.array(o2['M'], dtype=X5.MDT)])
    rep['gearH_rows'] = f'{len(X)} vs stored {len(zo["X"])}'
    same_meta = len(M) == len(zo['meta']) and all(np.array_equal(M[f], zo['meta'][f]) for f in ('record', 'rev0', 'class_name'))
    rep['gearH_meta_equal'] = bool(same_meta)
    rep['gearH_features_bit_equal'] = bool(same_meta and np.array_equal(X, zo['X']))
    if same_meta:
        rep['gearH_features_max_rel_diff'] = float(np.max(np.abs(X - zo['X']) / np.maximum(np.abs(zo['X']), 1e-300)))
    rep['gearH_1000rpm_windows_produced'] = len(res['H'][1000]['X'])
    if same_meta:
        np.savez_compressed(f'{OUT}/views_gearh_raw.npz', W=dec16(np.concatenate([np.array(o3['W']), np.array(o2['W'])])),
                            E=dec16(np.concatenate([np.array(o3['E']), np.array(o2['E'])])))
    return rep

# ------------------------------------------------------------------ motor (MCC5-THU motor, Hugging Face)
def motor():
    import extract_motor as XMo, rzip
    X5 = XMo.X5; FS, SPR, WREV, HREV = XMo.FS, XMo.SPR, XMo.WREV, XMo.HREV
    def proc(raw_bytes, cls, tag, nom, base):   # = extract_motor.process, also returning ea windows
        A = np.loadtxt(io.BytesIO(raw_bytes), delimiter=',', usecols=(1, 2, 3, 4, 5), dtype=np.float64)
        n = len(A); et = X5.edge_times(A[:, 0]); segs, P = XMo.kept(et, A[:, 1], n, nom); t_all = np.arange(n) / FS
        Xf, W, E, M = [], [], [], []
        for si, s in enumerate(segs):
            e = et[(et >= s['t0']) & (et <= s['t1'])]
            if len(e) < WREV + 2: continue
            i0, i1 = int(np.floor(e[0] * FS)) - 1, int(np.ceil(e[-1] * FS)) + 2
            lo, hi = max(0, i0 - FS), min(n, i1 + FS)
            per = np.diff(e); fc = 102.4 / per.max(); v = A[lo:hi, 2:]
            vl = X5.lowpass(v, fc)
            sos_bp = signal.butter(4, [1000, 5000], 'bandpass', fs=FS, output='sos')
            env = np.abs(signal.hilbert(signal.sosfiltfilt(sos_bp, v, axis=0), axis=0))
            envl = X5.lowpass(env, fc); t = t_all[lo:hi]
            xa, _ = X5.to_angle(vl, t, e); ea, _ = X5.to_angle(envl, t, e)
            for w0 in range(0, len(e) - 1 - WREV + 1, HREV):
                p = per[w0:w0 + WREV]
                if p.max() > 1.1 * p.min(): continue
                j0, j1 = w0 * SPR, (w0 + WREV) * SPR
                r0, r1 = int(np.floor(e[w0] * FS)), int(np.ceil(e[w0 + WREV] * FS))
                Xf.append(XMo.feats_window(A[r0:r1, 2:], xa[j0:j1], ea[j0:j1]))
                W.append(xa[j0:j1].T.astype(np.float16)); E.append(ea[j0:j1].T.astype(np.float16))
                M.append((cls, base, tag, f'{base}#p{si}', nom, 60.0 / p.mean(), s['tq'], w0, float(e[w0])))
        return Xf, W, E, M
    z = rzip.open_zip(XMo.ZIP); todo = []
    for i in z.infolist():
        b = i.filename.split('/')[-1]
        if b.startswith('._') or not b.endswith('.csv'): continue
        m = XMo.RX.match(b)
        if m and m.group(1) in XMo.CLASSES: todo.append((i, m.group(1), int(m.group(2)), int(m.group(3))))
    todo.sort(key=lambda x: x[0].filename); assert len(todo) == 48
    out = {nom: dict(X=[], W=[], E=[]) for nom in XMo.NOMS}
    for i, cls, tag, nom in todo:
        ts = time.time(); base = os.path.splitext(i.filename.split('/')[-1])[0]
        Xf, W, E, M = proc(z.read(i.filename), cls, tag, nom, base)
        out[nom]['X'] += Xf; out[nom]['W'] += W; out[nom]['E'] += E
        print('motor', base, len(Xf), f'{time.time() - ts:.1f}s', flush=True)
    F = '/projects/sandbox/motor/features'
    zo, zs = np.load(f'{F}/feat_motor_open.npz'), np.load(f'{F}/feat_motor_sealed.npz')
    ref = {2000: zo['X'], 1000: zs['X1000'], 3000: zs['X3000']}
    rep = {}
    pool = np.load('/projects/sandbox/ab-gpu/data/ab_motor.npz')['W']
    pk = {hkey(pool[r]): r for r in range(len(pool))}; assert len(pk) == len(pool)
    Ep = np.zeros(pool.shape, np.float16); hit = np.zeros(len(pool), bool)
    for nom in XMo.NOMS:
        X = np.array(out[nom]['X'], np.float64)
        rep[f'motor_{nom}_features_bit_equal'] = bool(X.shape == ref[nom].shape and np.array_equal(X, ref[nom]))
        Wst = np.load(f'{F}/win_motor_{nom}.npz')['W']
        rep[f'motor_{nom}_windows_equal'] = bool(np.array_equal(np.array(out[nom]['W']), Wst))
        Wd = dec16m(np.array(out[nom]['W'])); Ed = dec16m(np.array(out[nom]['E']))
        for k in range(len(Wd)):
            r = pk.get(hkey(Wd[k]))
            if r is not None: Ep[r] = Ed[k]; hit[r] = True
    rep['motor_pool_rows_mapped'] = f'{int(hit.sum())}/{len(pool)}'
    np.savez_compressed(f'{OUT}/env_motor.npz', E=Ep, mapped=hit)
    return rep

# ------------------------------------------------------------------ HUST (local raw csv, whole-file envelope as extract_hust)
def hust():
    sys.path.insert(0, '/projects/sandbox/hust'); import extract_hust as XH
    man = json.load(open(f'{XH.HERE}/raw_manifest.json'))
    sos = signal.butter(4, [1000, 10000], 'bandpass', fs=XH.FS, output='sos')
    pool = np.load('/projects/sandbox/r1/data/ab_hust.npz')['W']
    pk = {hkey(pool[r]): r for r in range(len(pool))}; assert len(pk) == len(pool)
    Ep = np.zeros(pool.shape, np.float32); hit = np.zeros(len(pool), bool); rep = {}
    zo = np.load(f'{XH.HERE}/features/feat_hust_open.npz'); zs = np.load(f'{XH.HERE}/features/feat_hust_sealed.npz')
    ref = {40: zo['X'], 20: zs['X20'], 70: zs['X70']}
    for s in XH.SPEEDS:
        X = []
        for t, cls in XH.TYPES.items():
            p = f'{XH.HERE}/raw/Type{t}_{s}.csv'; assert XH.sha(p) == man[f'Type{t}_{s}.csv']['sha256']
            A = np.loadtxt(p, delimiter=',', skiprows=1)
            env = np.abs(signal.hilbert(signal.sosfiltfilt(sos, A, axis=0), axis=0))
            for w in range(XH.NWIN):
                x, e = A[w * XH.WL:(w + 1) * XH.WL].T, env[w * XH.WL:(w + 1) * XH.WL].T
                X.append(XH.feats(x, e)); r = pk.get(hkey(x.astype(np.float16)))
                if r is not None: Ep[r] = e; hit[r] = True
        rep[f'hust_{s}_features_bit_equal'] = bool(np.array_equal(np.array(X, np.float64), ref[s]))
        print('hust', s, 'done', flush=True)
    rep['hust_pool_rows_mapped'] = f'{int(hit.sum())}/{len(pool)}'
    np.savez_compressed(f'{OUT}/env_hust.npz', E=Ep, mapped=hit)
    return rep

if __name__ == '__main__':
    t0 = time.time(); rep = {}
    for k in sys.argv[1:]:
        rep.update(dict(gear=gear, motor=motor, hust=hust)[k]())
        print(json.dumps(rep, indent=1), flush=True)
    rep['seconds'] = round(time.time() - t0, 1)
    old = json.load(open(f'{OUT}/extract_report.json')) if os.path.exists(f'{OUT}/extract_report.json') else {}
    old.update(rep); json.dump(old, open(f'{OUT}/extract_report.json', 'w'), indent=1)
    print(json.dumps(rep, indent=1))
