"""Stage 2 transforms and v1 prediction. All inputs are label-free on the target side."""
import numpy as np
from sklearn.cluster import KMeans

import ab_frozen as AF
from v1_audit_predict import source_scale

METHODS = ('S0', 'S1', 'S2', 'S3')


def safe_std(std):
    return np.where(std == 0, 1., std)


def weighted_stats(adapt, means, labels, info, target_std):
    distances = np.sort(means, axis=1)
    best, second = distances[:, 0], distances[:, 1]
    margins = (second - best) / np.maximum(second, AF.EPS)
    raw = {int(key): value for key, value in info['raw_vmap'].items()}
    accepted = {q: cls for q, cls in raw.items()
                if best[q] < info['exp_t'] and second[q] > best[q] and margins[q] >= .10}
    counts = [int(sum(np.sum(labels == q) for q, c in accepted.items() if c == cls))
              for cls in (0, 1)]
    details = dict(accepted_clusters=sorted(accepted), accepted_counts=counts,
                   margins=margins.tolist(), effective_n=None)
    if min(counts) < 10:
        return None, dict(**details, fallback='fewer than 10 accepted windows in a class')
    weights = np.zeros(len(adapt))
    for cls in (0, 1):
        group = [q for q, c in accepted.items() if c == cls]
        total = sum(margins[q] for q in group)
        for q in group:
            mask = labels == q
            weights[mask] = .5 * margins[q] / (total * mask.sum())
    np.testing.assert_allclose(weights.sum(), 1., rtol=0, atol=1e-12)
    effective = float(1 / np.square(weights).sum())
    details['effective_n'] = effective
    if effective < 20 and not np.isclose(effective, 20, rtol=0, atol=1e-12):
        return None, dict(**details, fallback='effective sample size below 20')
    center = np.average(adapt, axis=0, weights=weights)
    spread = np.sqrt(np.average(np.square(adapt - center), axis=0, weights=weights))
    if not np.isfinite(center).all() or not np.isfinite(spread).all():
        return None, dict(**details, fallback='non-finite weighted statistics')
    constant = target_std == 0
    floor = np.maximum(.1 * target_std, AF.EPS)
    clipped = (~constant) & (spread < floor)
    divisor = np.where(constant, 1., np.maximum(spread, floor))
    return (center, divisor), dict(**details, fallback=None, constant_columns=int(constant.sum()),
                                  clipped_columns=int(clipped.sum()),
                                  clipped_fraction=float(clipped.mean()))


def cluster(source_classes, adapt, evaluation, known, rho, seed):
    fitted = KMeans(n_clusters=AF.K, n_init=10, random_state=seed).fit(adapt)
    labels = fitted.labels_
    if len(np.unique(labels)) != AF.K:
        raise ValueError('A registered initial cluster is empty')
    energy, _ = AF.energy_matrix(adapt, labels, AF.K, source_classes, seed)
    if not np.isfinite(energy).all():
        raise ValueError('Non-finite energy distances')
    mapping, info = AF.match_OT(energy, True)
    groups, _ = AF.merge_unknown([q for q in range(AF.K) if q not in mapping],
                                 AF.subsamples(adapt, labels, AF.K, seed), rho)
    nearest = AF.nearest(evaluation, fitted.cluster_centers_)
    classes = np.array([known[mapping[q]] if q in mapping else 100 + groups[q]
                        for q in range(AF.K)], dtype=np.int64)
    final = classes[nearest]
    distances = energy.min(axis=1)
    record = dict(final=final, eval_distance=distances[nearest], K_hat_u=len(set(groups.values())),
                  frac_pred_unknown=float(np.mean(final >= 100)),
                  cluster_min_distance=distances.tolist(), otsu_threshold=info['exp_t'],
                  otsu_log_threshold=info['t'], fallback_steps=info['log'])
    return record, energy, labels, info


def predict(raw, standardized, seed):
    source, base_a, base_e = AF.deshift(*(standardized[k] for k in ('Xs', 'Xa', 'Xe')))
    adapt, evaluation = raw['Xa'], raw['Xe']
    sx = raw['Xs']
    ms, ss = sx.mean(0), safe_std(sx.std(0))
    mt, std = adapt.mean(0), adapt.std(0)
    rho, halves = source_scale(source, raw, seed)
    known = raw['known']
    classes = [source[raw['lab'] & (raw['ys'] == c)] for c in known]
    base, distances, labels, info = cluster(classes, base_a, base_e, known, rho, seed)
    result = {'S0': base}
    # Use the same target centering and L2 path as v1 for the scale-only arm.
    scaled_a, scaled_e = (adapt - mt) / ss, (evaluation - mt) / ss
    mean = scaled_a.mean(0)
    views = {'S1': (AF.norm(scaled_a - mean), AF.norm(scaled_e - mean)),
             'S2': (AF.norm((adapt - ms) / ss), AF.norm((evaluation - ms) / ss))}
    stats, audit = weighted_stats(adapt, distances, labels, info, std)
    if stats is None:
        result['S3'] = dict(base)
    else:
        center, divisor = stats
        views['S3'] = (AF.norm((adapt - center) / divisor), AF.norm((evaluation - center) / divisor))
    for method, (xa, xe) in views.items():
        try:
            if not np.isfinite(xa).all() or not np.isfinite(xe).all():
                raise ValueError('Non-finite target transform')
            result[method] = cluster(classes, xa, xe, known, rho, seed)[0]
        except (ValueError, RuntimeError) as error:
            result[method] = dict(error=f'{type(error).__name__}: {error}')
    result['S3']['weighted_audit'] = audit
    for record in result.values():
        record.update(rho_s=rho, rho_halves=halves, std_ratio=(std / ss).tolist())
    return result
