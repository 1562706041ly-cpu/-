"""CPU prediction for the v1 audit. No target labels enter this module."""
import numpy as np
import torch
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import cdist, squareform
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from torch import nn
from torch.nn import functional as F

import ab_frozen as AF
from audit_helpers import (
    assert_msp_non_degenerate, assert_source_classifier_learned, assert_unit_sphere,
)

MAIN = ('B0', 'B1', 'B2', 'A1', 'A2', 'A3', 'A4')
METHODS = MAIN + ('B1-oracle', 'B2-oracle', 'A3-oracle')
UNASSIGNED = 100


class InfeasibleFixedCount(ValueError):
    """The registered exact cut cannot be achieved with the available leaves."""


def fixed_groups(ids, distance, count):
    if len(ids) < count:
        raise InfeasibleFixedCount(f'Exact K={count} needs at least {count} unknown initial clusters; got {len(ids)}')
    if len(ids) == count:
        return dict(zip(ids, range(count)))
    tree = linkage(squareform(distance, checks=False), method='average')
    labels = cut_tree(tree, n_clusters=count).ravel()
    if len(set(labels)) != count:
        raise RuntimeError('Hierarchy cut failed to produce the registered K')
    return {q: int(label) for q, label in zip(ids, labels)}


def source_scale(source, data, seed):
    rho, halves = AF.rho_source(source, data, seed)
    if any(h['n0'] == 0 or h['n1'] == 0 or not np.isfinite(h['E']) for h in halves):
        raise ValueError('Invalid source split for rho_s')
    return rho, halves


def source_threshold_match(energy, threshold):
    """Same fallback and tie breaking as ab_frozen.match_OT."""
    nearest = energy.argmin(1)
    scores = energy.min(1)
    mapping = {q: int(c) for q, c in enumerate(nearest) if scores[q] <= threshold}
    counts = len(mapping)
    actions = []
    for cls in range(energy.shape[1]):
        if cls in mapping.values():
            continue
        candidates = [q for q in range(len(nearest)) if q not in mapping]
        if not candidates:
            candidates = [q for q, c in mapping.items() if list(mapping.values()).count(c) >= 2]
        q = min(candidates, key=lambda j: (energy[j, cls], j))
        actions.append(dict(step=3, c=cls, q=q, E=float(energy[q, cls]), was_known=q in mapping))
        mapping[q] = cls
    if len(mapping) == len(nearest):
        candidates = [q for q, c in mapping.items() if list(mapping.values()).count(c) >= 2]
        q = max(candidates, key=lambda j: (scores[j], -j))
        actions.append(dict(step=4, q=q, e=float(scores[q]), was_class=mapping.pop(q)))
    return mapping, actions, counts


def result(final, groups, diagnostics):
    return dict(final=final, K_hat_u=len(set(groups.values())),
                frac_pred_unknown=float(np.mean(final >= 100)), **diagnostics)


def cluster_methods(preprocessed, data, seed, rho, halves, variants):
    source, adapt, evaluation = preprocessed
    km = KMeans(n_clusters=AF.K, n_init=10, random_state=seed).fit(adapt)
    if len(set(km.labels_)) != AF.K:
        raise ValueError('A registered initial v1 cluster is empty')
    classes = [source[data['lab'] & (data['ys'] == c)] for c in data['known']]
    energy, _ = AF.energy_matrix(adapt, km.labels_, AF.K, classes, seed)
    subsets = AF.subsamples(adapt, km.labels_, AF.K, seed)
    eval_clusters = AF.nearest(evaluation, km.cluster_centers_)
    otsu_mapping, info = AF.match_OT(energy, True)
    output = {}
    for method in variants:
        mapping, fallback, threshold, below = otsu_mapping, info['log'], info['exp_t'], info['n_below']
        if method == 'A2':
            threshold = 1.5 * rho
            mapping, fallback, below = source_threshold_match(energy, threshold)
        ids = [q for q in range(AF.K) if q not in mapping]
        groups, distances = AF.merge_unknown(ids, subsets, rho)
        if method == 'A4':
            try:
                groups = fixed_groups(ids, distances, 3)
            except InfeasibleFixedCount as error:
                output[method] = dict(error=str(error), initial_unknown=len(ids))
                continue
        cluster_labels = np.array([data['known'][mapping[q]] if q in mapping else 100 + groups[q]
                                   for q in range(AF.K)], dtype=np.int64)
        output[method] = result(cluster_labels[eval_clusters],
                                groups, dict(rho_s=rho, rho_halves=halves, threshold=threshold,
                                             otsu_log_threshold=info['t'], fallback=fallback, below=below,
                                             initial_unknown=len(ids), effective_K0=AF.K))
    return output


def singleton_scores(windows, source_class):
    """Vectorized V-statistic singleton distance, with bounded work arrays."""
    within = AF.chord(source_class, source_class).mean()
    return np.concatenate([2 * AF.chord(chunk, source_class).mean(axis=1) - within
                           for chunk in np.array_split(windows, max(1, (len(windows) + 255) // 256))])


def mahalanobis(source_classes, adapt, evaluation):
    means = [windows.mean(axis=0) for windows in source_classes]
    estimator = LedoitWolf().fit(np.concatenate([w - m for w, m in zip(source_classes, means)]))
    if not np.isfinite(estimator.precision_).all() or not np.isfinite(estimator.shrinkage_):
        raise ValueError('Invalid Ledoit-Wolf fit')
    def scores(x):
        return np.column_stack([np.einsum('ij,jk,ik->i', x - m, estimator.precision_, x - m)
                                for m in means])
    return scores(adapt), scores(evaluation), dict(shrinkage=float(estimator.shrinkage_))


def msp(source, data, adapt, evaluation, seed):
    for windows in (source, adapt, evaluation):
        assert_unit_sphere(windows)
    torch.manual_seed(seed)
    sampler = torch.Generator(device='cpu').manual_seed(seed + 10000)
    x = torch.as_tensor(source[data['lab']], dtype=torch.float32, device='cpu')
    y = torch.as_tensor(data['ys'][data['lab']], dtype=torch.long, device='cpu')
    indices = [torch.where(y == cls)[0] for cls in (0, 1)]
    model = nn.Sequential(nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                          nn.Linear(128, 64), nn.Linear(64, 2))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(2000):
        batch = torch.cat([ix[torch.randint(len(ix), (16,), generator=sampler)] for ix in indices])
        optimizer.zero_grad()
        F.cross_entropy(model(x[batch]), y[batch]).backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        source_prob = model(x).softmax(dim=1).numpy()
        diagnostics = assert_msp_non_degenerate(source_prob)
        diagnostics.update(assert_source_classifier_learned(y.numpy(), source_prob))
        probabilities = [model(torch.as_tensor(w, dtype=torch.float32)).softmax(dim=1).numpy()
                         for w in (adapt, evaluation)]
    for name, prob in zip(('adapt', 'eval'), probabilities):
        diagnostics[name] = assert_msp_non_degenerate(prob)
    return 1 - probabilities[0].astype(float), 1 - probabilities[1].astype(float), diagnostics


def unknown_partition(windows, rho, seed):
    k = min(AF.K, len(windows))
    if k <= 1:
        labels = np.zeros(len(windows), dtype=int)
        return labels, list(range(k)), ({0: 0} if k else {}), []
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(windows)
    ids = sorted(set(labels.tolist()))
    groups, distances = AF.merge_unknown(ids, AF.subsamples(windows, labels, k, seed), rho)
    return labels, ids, groups, distances


def assign_unknown(adapt, evaluation, labels, groups):
    if not groups:
        return np.full(len(evaluation), UNASSIGNED, dtype=np.int64)
    merged = np.array([groups[q] for q in labels])
    ids = np.array(sorted(set(groups.values())))
    centers = np.stack([adapt[merged == group].mean(axis=0) for group in ids])
    return 100 + ids[AF.nearest(evaluation, centers)]


def sample_methods(adapt, evaluation, scores_a, scores_e, known, rho, halves, seed, base, extra):
    scores = scores_a.min(axis=1)
    t, below, _ = AF.otsu_split(scores)
    rejected = np.log(np.maximum(scores_e.min(axis=1), AF.EPS)) > t
    unknown_adapt = adapt[~below]
    labels, ids, groups, distances = unknown_partition(unknown_adapt, rho, seed)
    shared = dict(rho_s=rho, rho_halves=halves, threshold=float(np.exp(t)), otsu_log_threshold=t,
                  initial_unknown=len(ids), effective_K0=min(AF.K, len(unknown_adapt)),
                  rejected_adapt=len(unknown_adapt), **extra)
    output = {}
    for method, partition in ((base, groups), (base + '-oracle', None)):
        if partition is None:
            try:
                partition = fixed_groups(ids, distances, 3)
            except InfeasibleFixedCount as error:
                output[method] = dict(error=str(error), initial_unknown=len(ids))
                continue
        final = np.asarray(known)[scores_e.argmin(axis=1)]
        final[rejected] = assign_unknown(unknown_adapt, evaluation[rejected], labels, partition)
        output[method] = result(final, partition, shared)
    return output


def predict(data, raw, seed):
    # Every main method receives the same arrays from one call.
    pre = AF.deshift(*(data[key] for key in ('Xs', 'Xa', 'Xe')))
    source, adapt, evaluation = pre
    rho, halves = source_scale(source, data, seed)
    output = cluster_methods(pre, data, seed, rho, halves, ('B0', 'A2', 'A4'))
    unscaled = AF.deshift(*(raw[key] for key in ('Xs', 'Xa', 'Xe')))
    rho_a1, halves_a1 = source_scale(unscaled[0], raw, seed)
    output.update(cluster_methods(unscaled, raw, seed, rho_a1, halves_a1, ('A1',)))
    classes = [source[data['lab'] & (data['ys'] == c)] for c in data['known']]
    ma, me, maha_info = mahalanobis(classes, adapt, evaluation)
    pa, pe, msp_info = msp(source, data, adapt, evaluation, seed)
    ea, ee = [np.column_stack([singleton_scores(x, q) for q in classes]) for x in (adapt, evaluation)]
    for method, sa, se, extra in (('B1', ma, me, maha_info), ('B2', pa, pe, msp_info), ('A3', ea, ee, {})):
        output.update(sample_methods(adapt, evaluation, sa, se, data['known'], rho, halves, seed, method, extra))
    return output
