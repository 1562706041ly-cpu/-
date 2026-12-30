"""N8-C1-D0: cross-speed dual-space matching audit (no training).
Stage 1 (label-free, --stage dist): per (unit, seed) and space in {hand, OE, CNN}: cluster-to-known-class energy
  distances E[q, c] on the frozen F0 target clusters (same sub-sample indices), nearest class, unknown rank.
Stage 2 (--stage eval): target labels are read only here, after stage 1 files are written and hashed.
--stage manifest: sha256 + shape check of the CNN embedding files (no labels, no distances)."""
import argparse, glob, hashlib, json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_frozen as AF, n1_common as NC

LABEL_KEYS = ('|ya', '|ye')

def load_units_d0(path, with_target_labels):
    """Reads only the keys needed. Without target labels the '|ya' / '|ye' arrays are never read from the file."""
    with np.load(path) as zz:
        keys = [k for k in zz.files if with_target_labels or not k.endswith(LABEL_KEYS)]
        z = {k: zz[k] for k in keys}
    return z, [str(u) for u in z['units']]

def unit_rec_nolab(z, unit):
    g = lambda k: z[f'{unit}|{k}']
    return dict(task=str(g('task')), pos_s=g('pos_s'), pos_a=g('pos_a'), pos_e=g('pos_e'), ys=g('ys'), lab=g('lab'),
                known=[int(c) for c in g('known')], hand_a=g('hand_a'))

TASKS = ('100to50', '100to75', 'motor', 'gearm', 'h40to20', 'h40to70')
SPACES = ('hand', 'OE', 'CNN')

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()

def emb_path(a, unit, seed):
    return os.path.join(a.emb_dir, a.emb_name.format(unit=unit, seed=seed))

def load_cnn(a, unit, seed, u):
    z = np.load(emb_path(a, unit, seed)); ks, ka, ke = a.keys.split(',')
    Hs, Ha, He = (np.asarray(z[k], np.float64) for k in (ks, ka, ke))
    assert (len(Hs), len(Ha), len(He)) == (len(u['pos_s']), len(u['pos_a']), len(u['pos_e'])), f'row mismatch {unit} s{seed}'
    assert np.isfinite(Hs).all() and np.isfinite(Ha).all() and np.isfinite(He).all(), f'non-finite {unit} s{seed}'
    return Hs, Ha, He

def spaces_of(a, unit, seed, u, ud, SPEC):
    lab = None
    out = {'hand': (ud[f'{unit}|hand_slab'].astype(np.float64), u['hand_a'].astype(np.float64))}
    V = NC.oe_views(SPEC[u['task']], u)
    return out, V

def dist_job(a, unit, seed, Z, UD, SPEC):
    assert not any(k.endswith(LABEL_KEYS) for k in Z), 'target labels present in the label-free stage'
    u = unit_rec_nolab(Z, unit); f = NC.f0_rec(Z, unit, seed)
    lab = u['lab']; ys_lab = UD[f'{unit}|ys_lab']; known = u['known']
    assert np.array_equal(ys_lab, u['ys'][lab])
    S = {'hand': (UD[f'{unit}|hand_slab'].astype(np.float64), u['hand_a'].astype(np.float64))}
    V = NC.oe_views(SPEC[u['task']], u); S['OE'] = (V[0][lab], V[1])
    Hs, Ha, He = load_cnn(a, unit, seed, u); D = AF.deshift(Hs, Ha, He); S['CNN'] = (D[0][lab], D[1])
    rec = dict(unit=unit, seed=seed, K=AF.K, U_f0=[int(q) for q in f['U']], spaces={})
    for sp, (Ssl, Sa) in S.items():
        E = np.array([[AF.energy(Sa[f['sub'][q]], Ssl[ys_lab == c]) for c in known] for q in range(AF.K)])
        if sp == 'hand':                                   # label-free reproduction check of the frozen v1 matching
            ot, _ = AF.match_OT(E, True)
            assert {int(k): int(v) for k, v in ot.items()} == f['ot'], f'hand matching != F0 ({unit} s{seed})'
        nearest = E.argmin(1); score = E.min(1)
        m = len(f['U']); top = set(np.argsort(-score, kind='stable')[:m].tolist())
        rec['spaces'][sp] = dict(E=E.tolist(), nearest=[int(known[i]) for i in nearest], unk_score=score.tolist(),
                                 unk_top=sorted(int(q) for q in top))
    h, c = rec['spaces']['hand'], rec['spaces']['CNN']
    dn = {q for q in range(AF.K) if h['nearest'][q] != c['nearest'][q]}
    dr = set(h['unk_top']) ^ set(c['unk_top'])
    rec['disagree_nearest'] = len(dn); rec['disagree_rank'] = len(dr) // 2
    rec['disagree_clusters'] = sorted(dn | dr); rec['disagree_union'] = len(dn | dr)
    return rec, S

def auroc(s, t):
    from scipy.stats import rankdata
    s, t = np.asarray(s, float), np.asarray(t, bool); n1, n0 = t.sum(), (~t).sum()
    if n1 == 0 or n0 == 0: return None
    r = rankdata(s); return float((r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def eval_job(rec, S, Z, unit, seed):
    """labels used here only."""
    u = NC.unit_rec(Z, unit); f = NC.f0_rec(Z, unit, seed); known = u['known']; ya = u['ya']
    ys_lab = u['ys'][u['lab']]
    maj, pur = [], []
    for q in range(AF.K):
        lab_, cnt = np.unique(ya[f['la'] == q], return_counts=True)
        maj.append(None if len(cnt) == 0 or (cnt == cnt.max()).sum() > 1 else int(lab_[cnt.argmax()]))
        pur.append(float(cnt.max() / cnt.sum()) if len(cnt) else None)
    isk = [m is not None and m in known for m in maj]; det = [m is not None for m in maj]
    out = dict(unit=unit, seed=seed, cluster_major=maj, cluster_purity=pur, spaces={})
    for sp, (Ssl, Sa) in S.items():
        R = rec['spaces'][sp]; E = np.array(R['E'])
        kq = [q for q in range(AF.K) if isk[q]]
        ident = [R['nearest'][q] == maj[q] for q in kq]
        per_cls = {int(c): (float(np.mean([R['nearest'][q] == c for q in kq if maj[q] == c])) if any(maj[q] == c for q in kq) else None) for c in known}
        ms = [-E[q, j] for q in kq for j in range(len(known))]; mt = [known[j] == maj[q] for q in kq for j in range(len(known))]
        dq = [q for q in range(AF.K) if det[q]]
        rho, _ = AF.rho_source(Ssl, dict(known=known, lab=np.ones(len(Ssl), bool), ys=ys_lab), seed)
        rng = np.random.default_rng(0); cap = lambda Y: Y[rng.choice(len(Y), min(300, len(Y)), replace=False)]
        sh = [AF.energy(cap(Ssl[ys_lab == c]), cap(Sa[ya == c])) / rho for c in known if (ya == c).sum() > 1]
        out['spaces'][sp] = dict(n_known_clusters=len(kq), identity_acc=(float(np.mean(ident)) if ident else None), identity_per_class=per_cls,
                                 match_auroc=auroc(ms, mt), unk_auroc=auroc([R['unk_score'][q] for q in dq], [not isk[q] for q in dq]),
                                 shift=(float(np.mean(sh)) if sh else None), rho=float(rho), correct=[bool(x) for x in ident], known_q=kq)
    h, c = out['spaces']['hand'], out['spaces']['CNN']
    out['complement'] = dict(cnn_right_hand_wrong=int(sum(cc and not hh for hh, cc in zip(h['correct'], c['correct']))),
                             hand_right_cnn_wrong=int(sum(hh and not cc for hh, cc in zip(h['correct'], c['correct']))))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('manifest', 'dist', 'eval'), required=True)
    ap.add_argument('--data', default=r'D:\ab\ab1\data'); ap.add_argument('--d0data', required=True)
    ap.add_argument('--emb_dir', required=True); ap.add_argument('--emb_name', default='{unit}_s{seed}_C.npz')
    ap.add_argument('--keys', default='Hs,Ha,He'); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    Z, units = load_units_d0(os.path.join(a.data, 'units_n1.npz'), with_target_labels=False)
    jobs = [(u, s) for u in units for s in (0, 1, 2)]
    if a.stage == 'manifest':
        man = {}
        for u, s in jobs:
            p = emb_path(a, u, s); ur = unit_rec_nolab(Z, u); load_cnn(a, u, s, ur)
            man[os.path.basename(p)] = sha(p)
        json.dump(dict(n=len(man), emb_name=a.emb_name, keys=a.keys, sha256=man), open(os.path.join(a.out, 'manifest_d0_cnn.json'), 'w'), indent=1)
        print('manifest:', len(man), 'embedding files OK ->', os.path.join(a.out, 'manifest_d0_cnn.json')); return
    with np.load(a.d0data) as zz: UD = {k: zz[k] for k in zz.files}
    SPEC = {t: np.load(os.path.join(a.data, f'spec_{t}_f16.npy'), mmap_mode='r') for t in TASKS}
    if a.stage == 'dist':
        man = json.load(open(os.path.join(a.out, 'manifest_d0_cnn.json')))
        t0 = time.time(); R = []
        for k, (u, s) in enumerate(jobs, 1):
            assert sha(emb_path(a, u, s)) == man['sha256'][os.path.basename(emb_path(a, u, s))], 'embedding changed after manifest'
            rec, _ = dist_job(a, u, s, Z, UD, SPEC); R.append(rec)
            if k % 12 == 0: print(f'dist {k}/{len(jobs)}, {time.time() - t0:.0f} s', flush=True)
        p = os.path.join(a.out, 'd0_dist.json'); json.dump(R, open(p, 'w'))
        print('stage dist done; sha256', sha(p)); return
    man = json.load(open(os.path.join(a.out, 'manifest_d0_cnn.json')))
    dist = {(r['unit'], r['seed']): r for r in json.load(open(os.path.join(a.out, 'd0_dist.json')))}
    t0 = time.time(); keep = []
    for k, (u, s) in enumerate(jobs, 1):              # 1) reproduce stage 1 for all three spaces, still label-free
        assert sha(emb_path(a, u, s)) == man['sha256'][os.path.basename(emb_path(a, u, s))], 'embedding changed after manifest'
        rec, S = dist_job(a, u, s, Z, UD, SPEC)
        for sp in SPACES:
            assert rec['spaces'][sp] == dist[(u, s)]['spaces'][sp], f'stage-1 {sp} not reproduced ({u} s{s})'
        assert rec['disagree_clusters'] == dist[(u, s)]['disagree_clusters']
        keep.append((u, s, S))
        if k % 12 == 0: print(f'reproduce {k}/{len(jobs)}, {time.time() - t0:.0f} s', flush=True)
    print('stage-1 reproduced for hand, OE, CNN in all runs; reading target labels now', flush=True)
    ZL, _ = load_units_d0(os.path.join(a.data, 'units_n1.npz'), with_target_labels=True)   # 2) labels only from here
    E_ = []
    for u, s, S in keep:
        E_.append(eval_job(dist[(u, s)], S, ZL, u, s))
    json.dump(E_, open(os.path.join(a.out, 'd0_eval.json'), 'w')); print('stage eval done')

if __name__ == '__main__':
    main()
