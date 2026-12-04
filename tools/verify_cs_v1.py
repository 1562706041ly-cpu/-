"""Verify data-cs-v1 end to end, recomputing everything from the raw column cache.

Checks (each printed as OK / FAIL; exit code 1 if any FAIL):
  A  raw cache: sha256 of every cached column equals the manifest; shapes / dtype; only domains 100 and 50.
  B  exclusion rule: rms recomputed from the cache (valid + excluded columns); the rule applied to the recomputed
     rms gives exactly the manifest flags and the directory placement; no pool window uses an excluded column.
  C  pool: 160 windows per (domain, installation); column / start equal the placement rule; windows inside one
     column do not overlap; record == column // 5; class / severity metadata; X equals the cache slice exactly.
  D  splits: X_src / X_tgt equal the pool rows given by meta pool_index (and therefore the raw cache); source rows
     are 100 %, target rows 50 %; installations = the 5 classes of the combination; y from the label map; no
     record on both T_adapt and T_eval; each record on one side only; fold b = swapped fold a; every target
     installation has >= 2 records and every class has windows on both sides; split_feasible flag.
  E  labels: labelled only in known classes; exactly 10 % of known-class source windows; equal per class; per
     installation as the rule; equals the seeded selection; same in folds a and b; nothing labelled in the target.
  F  sealed 75 %: no 75 % path or domain value in any npz string array, json, tsv or md of the package; cache
     tree and manifest archive paths only 100 / 50.
  G  delivery: every part sha256; merged sha256; merged float16 file equals the float32 original cast to float16.
  H  determinism: pool, splits and delivery regenerated twice from the cache into temporary folders; every sha256
     identical to the package files and between the two runs.
  I  SHA256SUMS_cs_v1.txt matches the files.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_cs_v1 import (CLASS_OF, CLASSES, COLS_PER_RECORD, COMBOS, DOMAINS, EXCL_TOL, FOLDS, INSTALLATIONS,  # noqa
                          LABEL_SEED, N_PER_INST, ROOT, SOURCE, TARGET, WIN, col_file, column_rms, exclusion,
                          load_json, severity, sha256_file)

HERE = os.path.dirname(os.path.abspath(__file__))
SEALED = re.compile(r'Motor-2[/_ ]75|/75/|sealed_75')
RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append((name, bool(ok), detail))
    print(f"{'OK  ' if ok else 'FAIL'} {name}{(' | ' + detail) if detail else ''}", flush=True)


def regenerate(dest):
    if os.path.exists(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    py = sys.executable
    subprocess.run([py, os.path.join(HERE, 'make_pool_cs_v1.py'), '--out', dest], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([py, os.path.join(HERE, 'make_splits_cs_v1.py'), '--pool', os.path.join(dest, 'pool_cs_v1.npz'),
                    '--out', os.path.join(dest, 'splits')], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([py, os.path.join(HERE, 'make_delivery_cs_v1.py'), '--root', dest], check=True,
                   stdout=subprocess.DEVNULL)
    files = ['pool_cs_v1.npz', 'pool_cs_v1.json', 'splits/split_assignment_cs_v1.tsv', 'splits/splits_cs_v1.json',
             'delivery/parts_sha256_cs_v1.json'] + \
        [f'splits/cs_{c}_fold{f}.npz' for c in COMBOS for f in FOLDS] + \
        sorted(os.path.relpath(p, dest) for p in glob.glob(os.path.join(dest, 'delivery', 'parts', '*')))
    out = {f: sha256_file(os.path.join(dest, f)) for f in files}
    shutil.rmtree(dest)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-determinism', action='store_true')
    ap.add_argument('--tmp', default='/projects/sandbox/.work/cs_v1_determinism')
    a = ap.parse_args()
    man = load_json(os.path.join(ROOT, 'raw_cache', 'manifest_raw_cache_cs_v1.json'))

    # ---- A raw cache
    nbad, nfiles = 0, 0
    rms_re = {}
    for key, e in man['entries'].items():
        dom, inst = key.split('|')
        rr = []
        for c in e['columns']:
            p = col_file(dom, inst, c['column'], c['valid'])
            other = col_file(dom, inst, c['column'], not c['valid'])
            nfiles += 1
            if not os.path.exists(p) or os.path.exists(other) or sha256_file(p) != c['sha256']:
                nbad += 1
                rr.append([np.nan] * 4)
                continue
            arr = np.load(p)
            if arr.shape != (240000, 4) or arr.dtype != np.float32:
                nbad += 1
            rr.append(column_rms(arr))
        rms_re[key] = np.array(rr)
    check('A1 raw cache files: sha256, shape (240000, 4), float32, in the right tree', nbad == 0,
          f'{nfiles} columns, {nbad} bad')
    cached = set(glob.glob(os.path.join(ROOT, 'raw_cache', '*', '*', 'col_*.npy')) +
                 glob.glob(os.path.join(ROOT, 'raw_cache_excluded', '*', '*', 'col_*.npy')))
    listed = {col_file(*k.split('|'), c['column'], c['valid']) for k, e in man['entries'].items() for c in e['columns']}
    check('A2 no unlisted cache files', cached == listed, f'{len(cached)} files on disk, {len(listed)} listed')
    tops = {os.path.basename(p) for t in ('raw_cache', 'raw_cache_excluded')
            for p in glob.glob(os.path.join(ROOT, t, '*')) if os.path.isdir(p)}
    check('A3 cache domains are exactly 100 and 50', tops == set(DOMAINS), str(sorted(tops)))
    check('A4 manifest covers 16 installations x 2 domains',
          set(man['entries']) == {f'{d}|{i}' for d in DOMAINS for i in INSTALLATIONS}, f'{len(man["entries"])} entries')

    # ---- B exclusion
    bad, margin, excl = 0, 1.0, {}
    for key, e in man['entries'].items():
        valid, med, dev = exclusion(rms_re[key])
        flags = np.array([c['valid'] for c in e['columns']])
        mrms = np.array([c['rms'] for c in e['columns']])
        if not (valid == flags).all() or np.abs(mrms - rms_re[key]).max() > 1e-6:
            bad += 1
        margin = min(margin, float(np.abs(np.abs(dev) - EXCL_TOL).min()))
        excl[key] = [int(c) for c in np.where(~valid)[0]]
    check('B1 exclusion rule recomputed from the cache gives the manifest flags', bad == 0,
          f'{bad} folders differ; smallest | |dev| - 0.20 | = {margin:.4f}')
    nx = sum(len(v) for v in excl.values())
    check('B2 excluded columns', True, f'{nx} in total: ' + '; '.join(f'{k} {v}' for k, v in excl.items() if v))

    # ---- C pool
    pman = load_json(os.path.join(ROOT, 'pool_cs_v1.json'))
    psha = sha256_file(os.path.join(ROOT, 'pool_cs_v1.npz'))
    check('C0 pool sha256 equals pool_cs_v1.json', psha == pman['sha256'], psha)
    P = dict(np.load(os.path.join(ROOT, 'pool_cs_v1.npz')))
    X = P['X']
    check('C1 pool X shape / dtype', X.shape == (2 * 16 * N_PER_INST, 4, WIN) and X.dtype == np.float32, str(X.shape))
    sys.path.insert(0, HERE)
    from make_pool_cs_v1 import placement
    nb_pl = nb_x = nb_meta = nb_ov = nb_ex = 0
    for dom in DOMAINS:
        for inst in INSTALLATIONS:
            idx = np.where((P['domain'] == dom) & (P['installation'] == inst))[0]
            valid_cols = [c for c in range(man['entries'][f'{dom}|{inst}']['n_columns'])
                          if c not in excl[f'{dom}|{inst}']]
            pl = placement(valid_cols)
            if len(idx) != N_PER_INST or [(int(P['column'][i]), int(P['start'][i])) for i in idx] != pl:
                nb_pl += 1
            for i in idx:
                c, s = int(P['column'][i]), int(P['start'][i])
                if c in excl[f'{dom}|{inst}']:
                    nb_ex += 1
                if (P['record'][i] != c // COLS_PER_RECORD or P['class_name'][i] != CLASS_OF[inst]
                        or P['severity'][i] != severity(inst) or P['record_key'][i] != f'{dom}|{inst}|r{c // 5}'):
                    nb_meta += 1
            for c in sorted(set(P['column'][idx].tolist())):
                st = np.sort(P['start'][idx][P['column'][idx] == c])
                if (np.diff(st) < WIN).any() or st.min() < 0 or st.max() + WIN > 240000:
                    nb_ov += 1
                arr = np.load(col_file(dom, inst, c, True))
                for i in idx[P['column'][idx] == c]:
                    s = int(P['start'][i])
                    if not np.array_equal(X[i], arr[s:s + WIN, :].T):
                        nb_x += 1
    check('C2 160 windows per (domain, installation), placement rule reproduced', nb_pl == 0, f'{nb_pl} folders differ')
    check('C3 no window from an excluded column', nb_ex == 0, f'{nb_ex}')
    check('C4 windows non-overlapping and inside the column', nb_ov == 0, f'{nb_ov} columns bad')
    check('C5 metadata (record = column // 5, class, severity, record key)', nb_meta == 0, f'{nb_meta} bad')
    check('C6 every pool window equals the raw cache slice exactly', nb_x == 0, f'{len(X)} windows, {nb_x} differ')

    # ---- D / E splits
    S = {}
    for cname, cfg in COMBOS.items():
        used = cfg['known'] + cfg['unknown']
        insts = sorted(i for c in used for i in CLASSES[c])
        for fold in FOLDS:
            nm = f'{cname}_fold{fold}'
            D = dict(np.load(os.path.join(ROOT, 'splits', f'cs_{nm}.npz')))
            S[nm] = D
            ms, mt = D['meta_src'], D['meta_tgt']
            ok_x = np.array_equal(D['X_src'], X[ms['pool_index']]) and np.array_equal(D['X_tgt'], X[mt['pool_index']])
            check(f'D1 {nm} X_src / X_tgt equal pool rows (= raw cache)', ok_x)
            ok_dom = (P['domain'][ms['pool_index']] == SOURCE).all() and (P['domain'][mt['pool_index']] == TARGET).all()
            ok_ins = sorted(set(ms['installation'].tolist())) == insts and sorted(set(mt['installation'].tolist())) == insts
            ok_n = len(ms) == 160 * len(insts) == len(mt)
            ok_meta = all((ms[f] == P[g][ms['pool_index']]).all() and (mt[f] == P[g][mt['pool_index']]).all()
                          for f, g in (('installation', 'installation'), ('class_name', 'class_name'),
                                       ('record', 'record_key'), ('column', 'column'), ('start', 'start'),
                                       ('severity', 'severity')))
            ok_y = (np.array([used.index(c) for c in ms['class_name']]) == D['y_src']).all() and \
                   (np.array([used.index(c) for c in mt['class_name']]) == D['y_tgt']).all() and \
                   list(D['class_names']) == used and list(D['known_labels']) == [0, 1] and \
                   list(D['unknown_labels']) == [2, 3, 4]
            check(f'D2 {nm} domains, installations, counts, metadata, label map', ok_dom and ok_ins and ok_n and ok_meta
                  and ok_y, f'src {len(ms)} tgt {len(mt)}')
            part = D['part_tgt']
            ra, re_ = set(mt['record'][part == 0].tolist()), set(mt['record'][part == 1].tolist())
            one_side = all(len(set(part[mt['record'] == r].tolist())) == 1 for r in set(mt['record'].tolist()))
            check(f'D3 {nm} no record shared between T_adapt and T_eval', not (ra & re_) and one_side,
                  f'{len(ra)} adapt / {len(re_)} eval records, shared {len(ra & re_)}')
            nrec = {i: len(set(mt['record'][mt['installation'] == i].tolist())) for i in insts}
            both_inst = all(len(set(part[mt['installation'] == i].tolist())) == 2 for i in insts)
            both_cls = all(len(set(part[D['y_tgt'] == k].tolist())) == 2 for k in range(5))
            feas = all(v >= 2 for v in nrec.values())
            check(f'D4 {nm} every target installation >= 2 records, on both sides; every class on both sides',
                  feas and both_inst and both_cls and bool(D['split_feasible']) == feas,
                  f'min records {min(nrec.values())}')
            # E labels
            lab = D['lab_src']
            known = [used.index(c) for c in cfg['known']]
            nk = int(np.isin(D['y_src'], known).sum())
            per_cls = [int((lab & (D['y_src'] == k)).sum()) for k in known]
            from make_splits_cs_v1 import label_counts
            cnt, L = label_counts(cfg['known'])
            per_inst_ok = all(int((lab & (ms['installation'] == i)).sum()) == k for i, k in cnt.items())
            seeded = np.zeros(len(ms), bool)
            for i, k in cnt.items():
                sel = np.where(ms['installation'] == i)[0]
                perm = np.random.default_rng([LABEL_SEED, INSTALLATIONS.index(i)]).permutation(len(sel))
                seeded[sel[perm[:k]]] = True
            ok_lab = (not lab[~np.isin(D['y_src'], known)].any()) and int(lab.sum()) == L == round(0.1 * nk) and \
                len(set(per_cls)) == 1 and per_inst_ok and np.array_equal(seeded, lab) and 'lab_tgt' not in D
            check(f'E1 {nm} labels: known only, 10 % ({L}/{nk}), per class {per_cls}, per installation, seeded',
                  ok_lab, str(cnt))
        a_, b_ = S[f'{cname}_folda'], S[f'{cname}_foldb']
        check(f'D5 {cname} fold b = swapped fold a, same source and labels',
              np.array_equal(a_['part_tgt'], 1 - b_['part_tgt']) and np.array_equal(a_['lab_src'], b_['lab_src'])
              and np.array_equal(a_['meta_src'], b_['meta_src']) and np.array_equal(a_['meta_tgt'], b_['meta_tgt']))
    # nested labelled sets for healthy installations
    def labset(nm, inst):
        D = S[nm]
        return set(D['meta_src']['pool_index'][D['lab_src'] & (D['meta_src']['installation'] == inst)].tolist())
    nest = all(labset('C2_folda', i) <= labset('C1_folda', i) and labset('C3_folda', i) == labset('C2_folda', i)
               for i in CLASSES['healthy'])
    check('E2 labelled healthy windows nested across combinations (C2 = C3 subset of C1)', nest)

    # ---- F sealed 75
    hits = []
    for p in [os.path.join(ROOT, 'pool_cs_v1.npz')] + glob.glob(os.path.join(ROOT, 'splits', '*.npz')):
        for k, v in np.load(p).items():
            if v.dtype.kind == 'U':
                vals = set(np.unique(v).tolist()) if v.dtype.names is None else set()
                if any(SEALED.search(str(x)) for x in vals):
                    hits.append(f'{p}:{k}')
                if k in ('domain', 'source_domain', 'target_domain') and not vals <= set(DOMAINS):
                    hits.append(f'{p}:{k} {vals}')
            if v.dtype.names:
                for f in v.dtype.names:
                    if v[f].dtype.kind == 'U' and any(SEALED.search(str(x)) for x in np.unique(v[f])):
                        hits.append(f'{p}:{k}.{f}')
    texts = [p for ext in ('json', 'tsv', 'md', 'txt') for p in glob.glob(os.path.join(ROOT, '**', f'*.{ext}'),
                                                                          recursive=True)]
    for p in texts:
        with open(p, encoding='utf-8') as f:
            if SEALED.search(f.read()):
                hits.append(p)
    pat = re.compile(r'^Vibration/Motor-2/(100|50)/([^/]+)/Vibration_Motor-2_\1_time-\2-ch[1245]\.csv$')
    for e in man['entries'].values():
        for ap_ in e['archive_paths']:
            m = pat.match(ap_)
            if not m or m.group(1) != e['domain'] or m.group(2) != e['installation']:
                hits.append(ap_)
    check('F1 no 75 % path or domain in npz / json / tsv / md / txt files; archive paths only 100 / 50',
          not hits, f'{len(texts)} text files, 7 npz scanned; hits: {hits[:5]}')

    # ---- G delivery
    dm = load_json(os.path.join(ROOT, 'delivery', 'parts_sha256_cs_v1.json'))
    bad, tmpd = 0, a.tmp + '_merge'
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'delivery', 'merge_cs_v1.py'), '--dest', tmpd],
                       capture_output=True, text=True)
    if r.returncode != 0:
        bad += 1
    big = [p for p in [os.path.join(ROOT, 'pool_cs_v1.npz')] + glob.glob(os.path.join(ROOT, 'splits', '*.npz'))
           if os.path.getsize(p) > 95e6]
    for name, d in dm['files'].items():
        if any(pp['bytes'] >= 45e6 for pp in d['parts']):
            bad += 1
        if r.returncode == 0:
            M = np.load(os.path.join(tmpd, name))
            O = np.load(os.path.join(ROOT, d['original']))
            for k in O.files:
                want = O[k].astype(np.float16) if k in ('X', 'X_src', 'X_tgt') else O[k]
                if not np.array_equal(M[k], want):
                    bad += 1
            if sha256_file(os.path.join(ROOT, d['original'])) != d['original_sha256']:
                bad += 1
    shutil.rmtree(tmpd, ignore_errors=True)
    check('G1 delivery parts < 45 MB, sha256 of parts and merged files, float16 copy equals cast original',
          bad == 0 and len(dm['files']) == len(big), f'{len(dm["files"])} files, {len(big)} originals > 95 MB')

    # ---- H determinism
    if not a.skip_determinism:
        r1 = regenerate(a.tmp + '_1')
        r2 = regenerate(a.tmp + '_2')
        cur = {f: sha256_file(os.path.join(ROOT, f)) for f in r1}
        diff = [f for f in r1 if not (r1[f] == r2[f] == cur[f])]
        check('H1 determinism: two regenerations from the cache identical to the package', not diff,
              f'{len(r1)} files compared, differ: {diff}')

    # ---- I sums
    sums = os.path.join(ROOT, 'SHA256SUMS_cs_v1.txt')
    if os.path.exists(sums):
        bad = 0
        n = 0
        for line in open(sums, encoding='utf-8'):
            h, f = line.rstrip('\n').split('  ', 1)
            n += 1
            if sha256_file(os.path.join(ROOT, f)) != h:
                bad += 1
        check('I1 SHA256SUMS_cs_v1.txt', bad == 0, f'{n} files, {bad} differ')
    nf = sum(1 for r in RESULTS if not r[1])
    print(f'{len(RESULTS)} checks, {nf} failed')
    print('RESULT: ALL OK' if nf == 0 else 'RESULT: FAILED')
    sys.exit(1 if nf else 0)


if __name__ == '__main__':
    main()
