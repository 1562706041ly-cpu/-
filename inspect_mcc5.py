"""MCC5-THU gearbox (Mendeley v2) structure inspection. Runs on the user's PC, CPU only, numpy only.

Reads ONLY the 'speed' (key phase) and 'torque' columns of every CSV inside the downloaded zip (no extraction to disk).
Vibration columns are never parsed or analysed: only their names are recorded. Output: inspect_mcc5.json (< 2 MB).

For every file: size, number of rows, column names, 1-s speed / torque profile, and the steady segments
(speed range <= 2.5 % of the median and torque within +-max(0.3 Nm, 5 %) of the segment median for >= 2 s, speed > 100 rpm).
Speed from key-phase rising edges as in the dataset README (threshold 2). Torque is the measured input-shaft value.

Usage: python inspect_mcc5.py <zip, or folder containing it> [--nohash]
"""
import hashlib
import io
import json
import os
import platform
import sys
import time
import zipfile

import numpy as np

FS = 12800
EXPECTED_SHA = 'dcf7ba4b2d375c951ea57baf9bf90db4b3196982b324a13d85b187f286116b86'   # Mendeley v2
GRID = 0.25


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def rpm_profile(sp, n):
    on = sp > 2
    rise = np.where(np.diff(on.astype(np.int8)) == 1)[0] + 1
    g = np.arange(0, n / FS, GRID) + GRID / 2
    if len(rise) < 3:
        return g, np.zeros(len(g)), int(len(rise))
    tr = rise / FS
    per = np.diff(tr)
    mid = 0.5 * (tr[1:] + tr[:-1])
    rpm = np.interp(g, mid, 60.0 / per)
    near = np.searchsorted(tr, g)
    gap = np.minimum(np.abs(g - tr[np.clip(near - 1, 0, len(tr) - 1)]), np.abs(tr[np.clip(near, 0, len(tr) - 1)] - g))
    rpm[gap > 1.0] = 0.0                      # no key-phase pulse within 1 s: treated as stopped
    return g, rpm, int(len(rise))


def block_mean(x, n):
    m = int(round(GRID * FS))
    k = n // m
    return x[:k * m].reshape(k, m).mean(1)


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
            r, t = rpm[i:j + 1], tq[i:j + 1]
            out.append(dict(t0=round(i * GRID, 2), t1=round((j + 1) * GRID, 2), rpm_med=round(float(np.median(r)), 1),
                            rpm_range=round(float(np.ptp(r)), 1), torque_med=round(float(np.median(t)), 3),
                            torque_range=round(float(np.ptp(t)), 3)))
            i = j + 1
        else:
            i += 1
    return out


def one(z, info):
    with z.open(info) as f:
        head = f.readline().decode('utf-8', 'replace').strip().lstrip('\ufeff')
    cols = [c.strip().strip('"') for c in head.split(',')]
    low = [c.lower() for c in cols]
    rec = dict(name=info.filename, size=info.file_size, compressed=info.compress_size, columns=cols)
    if 'speed' not in low or 'torque' not in low:
        rec['error'] = 'speed/torque column not found'
        return rec
    with z.open(info) as f:
        a = np.loadtxt(io.TextIOWrapper(f, 'utf-8'), delimiter=',', skiprows=1,
                       usecols=(low.index('speed'), low.index('torque')), dtype=np.float64)
    n = len(a)
    g, rpm, n_edges = rpm_profile(a[:, 0], n)
    tq = block_mean(a[:, 1], n)
    m = min(len(rpm), len(tq))
    rpm, tq = rpm[:m], tq[:m]
    k = int(round(1 / GRID))
    rec.update(n_rows=int(n), duration_s=round(n / FS, 3), n_keyphase_edges=n_edges,
               speed_raw_min=float(a[:, 0].min()), speed_raw_max=float(a[:, 0].max()),
               rpm_1s=[round(float(v), 0) for v in rpm[:m // k * k].reshape(-1, k).mean(1)],
               torque_1s=[round(float(v), 3) for v in tq[:m // k * k].reshape(-1, k).mean(1)],
               steady=segments(rpm, tq))
    return rec


def resolve(path):
    """Accept a folder (largest .zip inside) or a zip. Mendeley 'Download All' wraps the data zip in an outer zip:
    if the zip holds no CSV but one inner .zip, the inner zip is extracted once next to it and used."""
    if os.path.isdir(path):
        zs = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith('.zip')]
        if not zs:
            sys.exit(f'no .zip in {path}')
        path = max(zs, key=os.path.getsize)
    z = zipfile.ZipFile(path)
    names = [i for i in z.infolist() if not i.is_dir()]
    if any(i.filename.lower().endswith('.csv') for i in names):
        return path, None
    inner = [i for i in names if i.filename.lower().endswith('.zip')]
    if len(inner) != 1:
        sys.exit(f'{path}: no CSV and not exactly one inner zip: {[i.filename for i in names][:10]}')
    dst = os.path.join(os.path.dirname(os.path.abspath(path)), os.path.basename(inner[0].filename))
    if not (os.path.exists(dst) and os.path.getsize(dst) == inner[0].file_size):
        import shutil
        free = shutil.disk_usage(os.path.dirname(os.path.abspath(path))).free
        if free < inner[0].file_size + (1 << 30):
            sys.exit(f'not enough free disk space to extract the inner zip ({inner[0].file_size / 1e9:.1f} GB needed)')
        print(f'outer zip detected; extracting inner zip ({inner[0].file_size / 1e9:.1f} GB) to {dst} (a few minutes) ...',
              flush=True)
        with z.open(inner[0]) as src, open(dst, 'wb') as out:
            shutil.copyfileobj(src, out, 1 << 22)
    return dst, os.path.basename(path)


def main():
    path, outer = resolve(sys.argv[1])
    print(f'data zip: {path}', flush=True)
    t0 = time.time()
    out = dict(zip=os.path.basename(path), outer_zip=outer, zip_size=os.path.getsize(path), python=sys.version.split()[0],
               numpy=np.__version__, platform=platform.platform())
    if '--nohash' not in sys.argv:
        print('computing sha256 of the zip (about 1-3 min) ...', flush=True)
        out['zip_sha256'] = sha256(path)
        out['zip_sha256_ok'] = out['zip_sha256'] == EXPECTED_SHA
        print('sha256 OK' if out['zip_sha256_ok'] else 'WARNING: sha256 differs from Mendeley v2', flush=True)
    z = zipfile.ZipFile(path)
    infos = [i for i in z.infolist() if not i.is_dir()]
    out['members'] = [dict(name=i.filename, size=i.file_size) for i in infos]
    csvs = [i for i in infos if i.filename.lower().endswith('.csv')]
    files = []
    for k, i in enumerate(csvs, 1):
        ts = time.time()
        try:
            files.append(one(z, i))
        except Exception as e:                          # keep going; the error is reported
            files.append(dict(name=i.filename, error=repr(e)[:300]))
        print(f'[{k}/{len(csvs)}] {os.path.basename(i.filename)} {time.time() - ts:.1f}s', flush=True)
    out['files'] = files
    out['seconds'] = round(time.time() - t0, 1)
    json.dump(out, open('inspect_mcc5.json', 'w', encoding='utf-8'), ensure_ascii=False)
    n_err = sum('error' in f for f in files)
    print(f'done: {len(files)} csv files, {n_err} errors, {out["seconds"]} s -> inspect_mcc5.json', flush=True)


if __name__ == '__main__':
    main()
