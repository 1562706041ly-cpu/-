"""Shared, importable, unit-testable pieces of the da-v2 methods (A2.1).

No training code lives here. T_eval (val_part == 1) is not used before the final evaluation: bundle_from_npz
loads the whole X_val / y_val arrays into memory (an npz array cannot be read partially) and keeps only the
val_part == 0 rows (T_adapt), then drops the arrays; the T_eval rows are read again and used only through
Bundle.load_eval(), which the runners call exactly once, in the final evaluation. Unknown-class labels are used
only by *_EVAL_ONLY diagnostics and by the final metrics.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score as nmi

# ----------------------------------------------------------------------------- frozen numbers (A2.1 sections 2, 3, 4)
EPS_ASSIGN, RHO_ASSIGN, FLOOR_ASSIGN = 0.05, 0.1, 0.1
ASSIGN_MAX_ITER, ASSIGN_TOL, ASSIGN_MIN_N = 200, 1e-6, 12
KAPPA_KNOWN, KAPPA_UNKNOWN, KAPPA_UNCERTAIN = 1.0, 0.625, 0.25
MIN_CAL_WINDOWS = 16
GROUP_KNOWN, GROUP_UNKNOWN, GROUP_UNCERTAIN = 0, 1, 2


# ----------------------------------------------------------------------------- ETF
def make_etf(K, d=128, seed=0):
    """Simplex ETF. Returns (K, d) float32, row k = k-th class vector, unit norm, pairwise cosine -1/(K-1).
    M = sqrt(K/(K-1)) * U (I - 11^T/K), U (d x K) with orthonormal columns (QR of a Gaussian matrix of
    numpy.random.default_rng(seed)); every column is L2-normalised again."""
    if K < 2 or d < K:
        raise ValueError('need 2 <= K <= d')
    g = np.random.default_rng(seed).standard_normal((d, K))
    U, _ = np.linalg.qr(g)                                   # (d, K), orthonormal columns
    M = np.sqrt(K / (K - 1.0)) * U @ (np.eye(K) - np.ones((K, K)) / K)
    M = M / np.linalg.norm(M, axis=0, keepdims=True)
    return M.T.astype(np.float32)


# ----------------------------------------------------------------------------- KL-relaxed balanced assignment (A2.1 section 3)
def _lse(a, axis):
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


def assign_objective(Q, S, eps=EPS_ASSIGN, rho=RHO_ASSIGN, b=None):
    """<Q,-S> - eps*H(Q) + rho*KL(c||b), H(Q) = -sum Q (log Q - 1), c = Q^T 1."""
    Q = np.asarray(Q, np.float64)
    K = Q.shape[1]
    b = np.full(K, 1.0 / K) if b is None else np.asarray(b, np.float64)
    c = Q.sum(0)
    H = -np.sum(Q * (np.log(np.maximum(Q, 1e-300)) - 1.0))
    kl = np.sum(c * (np.log(np.maximum(c, 1e-300)) - np.log(b)))
    return float(np.sum(Q * (-S)) - eps * H + rho * kl)


def relaxed_balanced_assign(S, eps=EPS_ASSIGN, rho=RHO_ASSIGN, floor=FLOOR_ASSIGN, b=None,
                            max_iter=ASSIGN_MAX_ITER, tol=ASSIGN_TOL):
    """KL-relaxed balanced assignment, spec A2.1 section 3 (log domain, float64, alternating scaling).

    S: (n, K) cosine matrix (values in [-1, 1]). Returns dict(Q, q, c, w, iters, g, f):
      Q rows sum to 1/n; c = Q^T 1 (sums to 1, c_k >= floor); q = row-normalised soft target;
      w_i = sum_k q_ik * (1/K) / c_k, rescaled to mean 1.
    Raises FloatingPointError on nan/inf, ValueError if K*floor > 1 or n < 1."""
    S = np.asarray(S, np.float64)
    if S.ndim != 2 or S.shape[0] < 1:
        raise ValueError('S must be (n, K) with n >= 1')
    if not np.isfinite(S).all():
        raise FloatingPointError('non-finite similarity matrix in relaxed_balanced_assign')
    n, K = S.shape
    if K * floor > 1.0 + 1e-12:
        raise ValueError('K * floor must be <= 1')
    b = np.full(K, 1.0 / K) if b is None else np.asarray(b, np.float64)
    logb = np.log(b)
    phi = rho / (rho + eps)
    logK = S / eps
    g = np.zeros(K)
    logn = np.log(n)
    logf_floor = np.log(floor) if floor > 0 else -np.inf
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        f = -logn - _lse(logK + g[None, :], axis=1)                      # (n,)
        a = _lse(f[:, None] + logK, axis=0)                              # (K,) log (K^T u)
        g_unc = phi * (logb - a)
        c_unc = np.exp(g_unc + a)
        g_new = np.where(c_unc < floor, logf_floor - a, g_unc) if floor > 0 else g_unc
        if not (np.isfinite(g_new).all() and np.isfinite(f).all()):
            raise FloatingPointError('non-finite dual variable in relaxed_balanced_assign')
        delta = float(np.max(np.abs(g_new - g)))
        g = g_new
        if delta < tol:
            break
    f = -logn - _lse(logK + g[None, :], axis=1)
    logQ = f[:, None] + logK + g[None, :]
    Q = np.exp(logQ)
    if not np.isfinite(Q).all():
        raise FloatingPointError('non-finite Q in relaxed_balanced_assign')
    c = Q.sum(0)
    q = Q / Q.sum(1, keepdims=True)
    w = (q * (1.0 / K) / np.maximum(c, 1e-12)[None, :]).sum(1)
    w = w / w.mean()
    return dict(Q=Q, q=q, c=c, w=w, iters=iters, g=g, f=f)


# ----------------------------------------------------------------------------- gate (A2.1 section 4)
def l2n(a, axis=-1):
    a = np.asarray(a, np.float64)
    return a / np.maximum(np.linalg.norm(a, axis=axis, keepdims=True), 1e-12)


def class_centers(z, y_idx, n_known):
    """mu_c = L2-normalised mean of the (weak-view) z of the labelled windows of known class c."""
    z, y_idx = np.asarray(z, np.float64), np.asarray(y_idx)
    return l2n(np.stack([z[y_idx == c].mean(0) for c in range(n_known)]))


def gate_scores(z, mu):
    """s(x) = max_c cos(z, mu_c) and the arg-max class. z need not be normalised."""
    cos = l2n(z) @ np.asarray(mu, np.float64).T
    return cos.max(1), cos.argmax(1)


def loio_calibrate(z_lab, y_lab, group_lab, n_known, min_windows=MIN_CAL_WINDOWS):
    """Calibration scores of the labelled windows, leave-one-GROUP-out (group = installation).
    A labelled window of class c and group g is compared only with the centre of the labelled windows of the
    SAME class from OTHER groups. Windows whose class has a single group are excluded (and counted).
    Returns dict(scores, used (bool mask over labelled windows), n_used, n_excluded). Raises if < min_windows used."""
    z_lab = l2n(z_lab)
    y_lab = np.asarray(y_lab)
    grp = np.asarray(group_lab).astype(str)
    scores = np.full(len(y_lab), np.nan)
    for c in range(n_known):
        for g in np.unique(grp[y_lab == c]):
            ref = (y_lab == c) & (grp != g)
            tgt = (y_lab == c) & (grp == g)
            if not ref.any():
                continue
            mu = l2n(z_lab[ref].mean(0))
            scores[tgt] = z_lab[tgt] @ mu
    used = np.isfinite(scores)
    n_used, n_excl = int(used.sum()), int((~used).sum())
    if n_used < min_windows:
        raise RuntimeError(f'gate calibration has only {n_used} windows (< {min_windows}); '
                           f'{n_excl} excluded because their class has a single group')
    return dict(scores=scores[used], used=used, n_used=n_used, n_excluded=n_excl)


def gate_thresholds(cal_scores, q_hi, q_lo):
    """t_hi, t_lo = q_hi / q_lo quantiles (fractions in [0,1]) of the calibration scores (linear interpolation)."""
    if not (0 <= q_lo <= q_hi <= 1):
        raise ValueError('need 0 <= q_lo <= q_hi <= 1 (fractions)')
    return float(np.quantile(cal_scores, q_hi)), float(np.quantile(cal_scores, q_lo))


def assign_groups(s_w, arg_w, s_s, arg_s, t_hi, t_lo):
    """Reliable known: s_w >= t_hi and strong-view arg-max class agrees. Reliable unknown: s_w < t_lo and s_s < t_lo.
    Everything else (incl. strong/weak disagreement) is uncertain. Returns int array of GROUP_* codes."""
    s_w, s_s, arg_w, arg_s = map(np.asarray, (s_w, s_s, arg_w, arg_s))
    grp = np.full(len(s_w), GROUP_UNCERTAIN, dtype=np.int64)
    grp[(s_w >= t_hi) & (arg_s == arg_w)] = GROUP_KNOWN
    grp[(s_w < t_lo) & (s_s < t_lo)] = GROUP_UNKNOWN
    return grp


def tentative_groups(s_w, t_hi, t_lo):
    """Weak-view-only grouping used to pick kappa before the strong view exists."""
    s_w = np.asarray(s_w)
    grp = np.full(len(s_w), GROUP_UNCERTAIN, dtype=np.int64)
    grp[s_w >= t_hi] = GROUP_KNOWN
    grp[s_w < t_lo] = GROUP_UNKNOWN
    return grp


KAPPA_BY_GROUP = np.array([KAPPA_KNOWN, KAPPA_UNKNOWN, KAPPA_UNCERTAIN], dtype=np.float32)


# ----------------------------------------------------------------------------- unknown clustering rule (E2, E3, OVANet)
def kmeans_unknown(F_adapt_rejected, F_eval_rejected, k=3, seed=0):
    """k-means on the L2-normalised features of the T_adapt windows rejected as unknown (n_init=10,
    random_state=seed); T_eval rejected windows get the nearest centre. Returns (labels_eval, info).
    With fewer than k adapt-rejected windows no clustering is possible: every eval window gets label 0 and
    info['status'] starts with 'insufficient'. This is NOT a technical failure."""
    Fa = np.asarray(F_adapt_rejected, np.float64)
    Fe = np.asarray(F_eval_rejected, np.float64)
    Fa = Fa if Fa.ndim == 2 else Fa.reshape(len(Fa), 0)
    Fe = Fe if Fe.ndim == 2 else Fe.reshape(len(Fe), 0)
    info = dict(status='ok', n_adapt_rejected=int(len(Fa)), n_eval_rejected=int(len(Fe)), k=k)
    if len(Fa) < k:
        info['status'] = f'insufficient_adapt_rejected(n={len(Fa)}<k={k})'
        info['centers'] = None
        return np.zeros(len(Fe), dtype=np.int64), info
    km = KMeans(k, n_init=10, random_state=seed).fit(l2n(Fa))
    info['centers'] = km.cluster_centers_.tolist()
    labels = km.predict(l2n(Fe)).astype(np.int64) if len(Fe) else np.zeros(0, dtype=np.int64)
    return labels, info


# ----------------------------------------------------------------------------- metrics
def cluster_acc(y, p, known, fixed_known_centers=False):
    """Copied verbatim from m2_paderborn_kr.py lines 475-509 (POST-HOC cluster accuracy; legacy metric)."""
    y = np.asarray(y).reshape(-1)
    raw_cluster_id = np.asarray(p).reshape(-1)
    known = [int(x) for x in known]
    cls, cl = np.unique(y), np.unique(raw_cluster_id)
    mp = {}
    if fixed_known_centers:
        mp.update({i: known[i] for i in range(len(known))})
        unknown_cl = [int(v) for v in cl if int(v) not in mp]
        unknown_cls = [int(t) for t in cls if int(t) not in known]
        w_unknown = np.zeros((len(unknown_cl), len(unknown_cls)), dtype=np.int64)
        for i, cluster_id in enumerate(unknown_cl):
            for j, true_label in enumerate(unknown_cls):
                w_unknown[i, j] = np.sum((raw_cluster_id == cluster_id) & (y == true_label))
        if w_unknown.size:
            r, c = linear_sum_assignment(-w_unknown)
            for i, j in zip(r, c):
                mp[unknown_cl[i]] = unknown_cls[j]
    else:
        w = np.zeros((len(cl), len(cls)), dtype=np.int64)
        for i, cluster_id in enumerate(cl):
            for j, true_label in enumerate(cls):
                w[i, j] = np.sum((raw_cluster_id == cluster_id) & (y == true_label))
        r, c = linear_sum_assignment(-w)
        mp.update({int(cl[i]): int(cls[j]) for i, j in zip(r, c)})
    pred_label = np.array([mp.get(int(v), -1) for v in raw_cluster_id])
    ok = pred_label == y
    old = np.isin(y, known)
    metrics = {"all": float(ok.mean()),
               "old": float(ok[old].mean()) if old.any() else float("nan"),
               "new": float(ok[~old].mean()) if (~old).any() else float("nan"),
               "nmi": float(nmi(y, raw_cluster_id))}
    return metrics, raw_cluster_id, pred_label, mp


def evaluate_clusters(KR, y, raw, known):
    """openset (KR.openset_metrics + known_recall_mean) and M2 block (cluster_acc, fixed known centres) on T_eval."""
    y, raw = np.asarray(y), np.asarray(raw)
    op = KR.openset_metrics(y, raw, known)
    op['known_recall_mean'] = float(np.mean([(raw[y == c] == i).mean() for i, c in enumerate(known)]))
    m2 = cluster_acc(y, raw, known, True)[0]
    return op, m2


# ----------------------------------------------------------------------------- data bundle
def window_norm(X):
    """Per-window, per-channel z-score (m2_paderborn_kr.py line 199-200, --norm window)."""
    X = np.asarray(X, np.float32)
    return ((X - X.mean(-1, keepdims=True)) / np.maximum(X.std(-1, keepdims=True), 1e-8)).astype(np.float32)


class Bundle:
    """One run's data: labelled+unlabelled source windows, T_adapt windows (unlabelled), and a lazy T_eval loader.

    Rows 0..n_src-1 are source windows, rows n_src.. are T_adapt windows (same order as the E0' concatenation).
    y_all holds true labels of ALL pool windows incl. T_adapt: diagnostic (yu) only. `meta` has per-SOURCE-row
    string arrays (train_installation, train_measurement, train_recording). cal_key / nuis_key name the meta
    fields used for leave-one-group-out calibration and for the nuisance record ids."""

    def __init__(self, name, X_src, y_src, meta, X_adapt, y_adapt, pool_src, pool_adapt, load_eval, known, unknown,
                 cal_key='train_installation', nuis_key='train_installation', is_pseudo=False, eval_part='T_eval'):
        self.name = name
        self.X_src, self.y_src, self.meta = X_src, np.asarray(y_src, np.int64), meta
        self.X_adapt, self.y_adapt = X_adapt, np.asarray(y_adapt, np.int64)
        self.pool_src = None if pool_src is None else np.asarray(pool_src, np.int64)
        self.pool_adapt = None if pool_adapt is None else np.asarray(pool_adapt, np.int64)
        self._load_eval = load_eval
        self.known, self.unknown = tuple(known), tuple(unknown)
        self.cal_key, self.nuis_key, self.is_pseudo, self.eval_part = cal_key, nuis_key, is_pseudo, eval_part

    @property
    def n_src(self):
        return len(self.y_src)

    @property
    def n_adapt(self):
        return len(self.y_adapt)

    @property
    def X_all(self):
        return np.concatenate([self.X_src, self.X_adapt]) if self.n_adapt else self.X_src

    @property
    def y_all(self):
        return np.concatenate([self.y_src, self.y_adapt])

    @property
    def pool_all(self):
        if self.pool_src is None:
            return None
        return np.concatenate([self.pool_src, self.pool_adapt])

    def load_eval(self):
        """The ONLY access to T_eval. Called once by the final evaluation. Returns (X_eval (n,C,L), y_eval)."""
        return self._load_eval()


def balanced_labels(rng, known, G, Rk, y_src):
    """Copied from m2_paderborn_kr.py lines 893-924 (balanced_labels). Same draws for the same rng state.
    G: group key array over SOURCE rows (train_installation), Rk: record key (train_measurement) or None,
    y_src: labels of the source rows. LABEL_RATIO = 0.1."""
    LABEL_RATIO = 0.1
    out = []
    for c in known:
        idx_c = np.where(y_src == c)[0]
        budget = int(LABEL_RATIO * len(idx_c))
        groups = list(np.unique(G[idx_c]))
        rng.shuffle(groups)
        quota = {g: budget // len(groups) + (1 if i < budget % len(groups) else 0) for i, g in enumerate(groups)}
        for g, q in quota.items():
            pool = idx_c[G[idx_c] == g]
            if Rk is None:
                out.append(rng.choice(pool, min(q, len(pool)), replace=False))
                continue
            recs = list(np.unique(Rk[pool]))
            rng.shuffle(recs)
            picked = []
            while len(picked) < min(q, len(pool)):          # round-robin over records: distinct records first
                for r in recs:
                    left = np.setdiff1d(pool[Rk[pool] == r], picked)
                    if len(left) and len(picked) < q:
                        picked.append(int(rng.choice(left)))
            out.append(np.array(picked))
    return np.concatenate(out).astype(int)


_TRAIN_KEYS = ('X_train', 'y_train', 'train_installation', 'train_measurement', 'train_recording', 'train_pool_index')


def _read_train(d, need_pool=True):
    out = {}
    for k in _TRAIN_KEYS:
        if k not in d.files:
            if k == 'train_pool_index' and not need_pool:
                continue
            raise KeyError(f'split file lacks {k}; fields={d.files}')
        out[k] = np.asarray(d[k])
    return out


def bundle_from_npz(path, known=(0, 1), unknown=(2, 3, 4), need_pool=True):
    """Main-split bundle: source = train rows, T_adapt = val rows with val_part == 0, T_eval (val_part == 1) lazy."""
    d = np.load(str(path), allow_pickle=False)
    tr = _read_train(d, need_pool)
    for k in ('X_val', 'y_val', 'val_part'):
        if k not in d.files:
            raise KeyError(f'split file lacks {k}; fields={d.files}')
    part = np.asarray(d['val_part']).reshape(-1).astype(int)
    if not set(np.unique(part).tolist()) <= {0, 1}:
        raise ValueError('val_part must be 0/1')
    ad = part == 0
    Xv, yv = np.asarray(d['X_val'], np.float32), np.asarray(d['y_val'], np.int64).reshape(-1)
    X_adapt, y_adapt = window_norm(Xv[ad]), yv[ad]
    pool_adapt = np.asarray(d['val_pool_index'], np.int64)[ad] if need_pool else None
    del Xv, yv

    def load_eval(_p=str(path)):
        dd = np.load(_p, allow_pickle=False)
        m = np.asarray(dd['val_part']).reshape(-1).astype(int) == 1
        return window_norm(np.asarray(dd['X_val'], np.float32)[m]), np.asarray(dd['y_val'], np.int64).reshape(-1)[m]

    meta = {k: tr[k].astype(str) for k in ('train_installation', 'train_measurement', 'train_recording')}
    return Bundle(Path(path).stem, window_norm(tr['X_train']), tr['y_train'].reshape(-1), meta, X_adapt, y_adapt,
                  tr.get('train_pool_index'), pool_adapt, load_eval, known, unknown)


def make_pseudo_target_splits(npz_dict, known=(0, 1), r_values=(0, 1)):
    """A2.1 section 7. For every known class the installations are sorted by name; run r takes the r-th as pseudo
    target and the others as source. Pseudo-target windows are ordered by train_recording key (ascending, unique
    keys ranked); even rank -> pseudo T_adapt, odd rank -> pseudo T_eval. Needs >= 2 records per pseudo-target
    installation. Unknown-class rows never participate. Uses only TRAIN rows (never X_val).
    Returns a list of dict(r, src, adapt, eval) with index arrays into the train rows."""
    y = np.asarray(npz_dict['y_train']).reshape(-1)
    inst = np.asarray(npz_dict['train_installation']).astype(str)
    rec = np.asarray(npz_dict['train_recording']).astype(str)
    out = []
    for r in r_values:
        src, adapt, ev = [], [], []
        for c in known:
            rows = np.where(y == c)[0]
            names = sorted(np.unique(inst[rows]).tolist())
            if len(names) < 2 or r >= len(names):
                raise ValueError(f'class {c}: need >= {r + 2} installations, found {names}')
            tgt_name = names[r]
            tgt = rows[inst[rows] == tgt_name]
            src.append(rows[inst[rows] != tgt_name])
            keys = sorted(np.unique(rec[tgt]).tolist())
            if len(keys) < 2:
                raise ValueError(f'pseudo target installation {tgt_name!r} (class {c}) has < 2 records')
            rank = {k: i for i, k in enumerate(keys)}
            rk = np.array([rank[k] for k in rec[tgt]])
            adapt.append(tgt[rk % 2 == 0])
            ev.append(tgt[rk % 2 == 1])
        out.append(dict(r=int(r), src=np.concatenate(src), adapt=np.concatenate(adapt), eval=np.concatenate(ev)))
    return out


def bundle_from_pseudo(path, r, known=(0, 1), need_pool=True):
    """Pseudo-target bundle from the TRAIN arrays of a split file (X_val and every val_* field are never read).
    Calibration and nuisance record ids use train_recording (a pseudo source has one installation per class)."""
    d = np.load(str(path), allow_pickle=False)
    tr = _read_train(d, need_pool)
    sp = [s for s in make_pseudo_target_splits(tr, known, (r,))][0]
    X = window_norm(tr['X_train'])
    y = tr['y_train'].reshape(-1)
    meta = {k: tr[k].astype(str)[sp['src']] for k in ('train_installation', 'train_measurement', 'train_recording')}
    pool = tr.get('train_pool_index')
    ev_idx = sp['eval']

    def load_eval():
        return X[ev_idx], y[ev_idx]

    return Bundle(f'{Path(path).stem}_pseudo{r}', X[sp['src']], y[sp['src']], meta, X[sp['adapt']], y[sp['adapt']],
                  None if pool is None else pool[sp['src']], None if pool is None else pool[sp['adapt']],
                  load_eval, known, (), cal_key='train_recording', nuis_key='train_recording', is_pseudo=True,
                  eval_part='pseudo_T_eval')


# ----------------------------------------------------------------------------- hyper-parameter selection rule (A2.1 section 7)
def select_best(scores, tol=0.01):
    """Index of the best grid point: the lowest index among those within `tol` of the maximum score."""
    s = np.asarray(scores, np.float64)
    if not np.isfinite(s).any():
        raise ValueError('no finite score')
    best = np.nanmax(s)
    return int(np.where(s >= best - tol - 1e-12)[0][0])


def e4_grid():
    """18 points, tau outermost, (q_hi, q_lo) innermost; index 0 = default (0.1, 0.1, (5,1))."""
    grid = []
    for tau in (0.1, 0.07, 0.2):
        for gamma in (0.1, 0.05, 0.2):
            for q_hi, q_lo in ((5.0, 1.0), (10.0, 2.0)):
                grid.append(dict(tau=tau, gamma=gamma, q_hi=q_hi, q_lo=q_lo))
    return grid


TRAILER_TAUS = (0.3, 0.1, 0.5)


# ----------------------------------------------------------------------------- results and hashes
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def code_hashes(code_dir=None):
    """sha256 of every top-level .py file of the delivery folder (tests are covered by code_manifest_A2_1.json)."""
    code_dir = Path(code_dir) if code_dir else Path(__file__).resolve().parent
    return {p.name: sha256_file(p) for p in sorted(code_dir.glob('*.py'))}


def _json_default(o):
    if hasattr(o, 'tolist'):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def write_results(out_dir, allres, code_dir=None):
    """Write results_exp2.json (same top-level layout as m2_paderborn_kr.py: {'PADERBORN_seed<N>': {...}}).
    The da_v2 block of every entry gets the code sha256 table."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = code_hashes(code_dir)
    for v in allres.values():
        v.setdefault('da_v2', {})['code_sha256'] = hashes
    tmp = out_dir / 'results_exp2.json.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(allres, f, ensure_ascii=False, indent=1, default=_json_default)
    os.replace(tmp, out_dir / 'results_exp2.json')
