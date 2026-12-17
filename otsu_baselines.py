"""cmp-otsu (register_cmp_otsu.md): same-input baselines with their ORIGINAL unknown rule and with a TARGET-DOMAIN
Otsu threshold on their own unknown score, from the same trained model (frozen cmp-feat code; scores captured by
wrapping, no code change).
Unknown score per method (larger = more unknown):  OSBP p(unknown); DANN entropy; OVANet OVA unknown probability;
MSP 1 - max softmax; MAHA min Mahalanobis distance.
Otsu rule: t = v34.otsu_split(score on T_adapt) (log scale, the same function as method v1); T_adapt / T_eval window
rejected iff log score > t. Rejected windows -> the same k = 3 k-means rule. DCC has no unknown score (unknowns are
private clusters) and is not included.
"""
import os, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/cmp-feat')
sys.path.insert(0, '/projects/sandbox/v34-cs')
import feat_baselines as FB                              # noqa: E402  (patches, load_cs, FeatEnc, _k3)
from feat_baselines import B2, BL, DC, CA, EV, torch, F  # noqa: E402
import v34                                               # noqa: E402

REC = {'calls': []}


def _otsu_rej(sa, se):
    t, _, _ = v34.otsu_split(np.maximum(sa, 1e-12))
    return np.log(np.maximum(sa, 1e-12)) > t, np.log(np.maximum(se, 1e-12)) > t


def deep(method, cs, seed):
    """returns dict rule -> (final, n_unk, status) for 'orig' and 'otsu'."""
    REC['calls'] = []
    if method in ('osbp', 'dann'):
        orig_apply = B2.apply_eval

        def rec_apply(fn, X, bs=256):
            out = orig_apply(fn, X, bs); REC['calls'].append(out); return out
        B2.apply_eval = rec_apply
        try:
            cfg = B2.OsbpConfig() if method == 'osbp' else B2.DannConfig()
            final_o, n_o, st_o, _, _ = (B2.run_osbp if method == 'osbp' else B2.run_dann)(cs, seed, cfg, lambda m: None)
        finally:
            B2.apply_eval = orig_apply
        (F_ad, O_ad), (F_ev, O_ev) = REC['calls']
        K = 2
        if method == 'osbp':
            P_ad = np.exp(O_ad - O_ad.max(1, keepdims=True)); P_ad /= P_ad.sum(1, keepdims=True)
            P_ev = np.exp(O_ev - O_ev.max(1, keepdims=True)); P_ev /= P_ev.sum(1, keepdims=True)
            sa, se = P_ad[:, K], P_ev[:, K]
            pk = np.minimum(O_ev.argmax(1), K - 1)
        else:
            ent = lambda P: -(P * np.log(np.maximum(P, 1e-300))).sum(1)
            sa, se = ent(O_ad), ent(O_ev)
            pk = O_ev.argmax(1)
        ra, re = _otsu_rej(sa, se)
        f2, n2, s2 = B2.k3_rule(F_ad, ra, F_ev, re, pk, [0, 1], seed)
        return dict(orig=(final_o, n_o, st_o), otsu=(f2, n2, s2), n_rej_otsu_adapt=int(ra.sum()))
    # ovanet
    orig_dec = BL.ova_decide

    def rec_dec(C1, C2, feat, thr=BL.OVA_THRESHOLD):
        p, u, r = orig_dec(C1, C2, feat, thr); REC['calls'].append(u.detach().double().cpu().numpy()); return p, u, r
    BL.ova_decide = rec_dec
    orig_bl = DC.balanced_labels
    DC.balanced_labels = lambda rng, known, G, Rk, y_src: (orig_bl(rng, known, G, Rk, y_src), np.asarray(cs.lab_idx, int))[1]
    try:
        bundle = CA.ovanet_bundle(cs)
        cfg = BL.BaseConfig(method='ovanet', steps=1500, warmup=0)
        res, art = BL.run_ovanet(bundle, cfg, seed, lambda m: None)
    finally:
        BL.ova_decide, DC.balanced_labels = orig_dec, orig_bl
    u = np.concatenate(REC['calls'])
    nl, na, ne = len(art['z_lab']), len(art['z_adapt']), len(art['z_eval'])
    assert len(u) == nl + na + ne
    sa, se = u[nl:nl + na], u[nl + na:]
    raw = np.asarray(art['raw_eval']['rule_kmeans'], np.int64)
    final_o = CA.raw_to_final(raw, 2, cs.known)
    # predicted known class of T_eval (raw < 2 for accepted; recompute argmax from raw where accepted, else from z)
    ra, re = _otsu_rej(sa, se)
    pk_all = np.where(raw < 2, raw, -1)
    # windows rejected by the original rule but accepted by Otsu need a known class: nearest labelled-class mean in z
    zl, yl = art['z_lab'], np.array([cs.known.index(int(c)) for c in cs.y_src[cs.lab_idx]])
    mu = np.stack([zl[yl == c].mean(0) for c in (0, 1)])
    near = np.argmin(((art['z_eval'][:, None, :] - mu[None]) ** 2).sum(-1), 1)
    pk = np.where(pk_all >= 0, pk_all, near)
    f2, n2, s2 = B2.k3_rule(art['z_adapt'], ra, art['z_eval'], re, pk, [0, 1], seed)
    return dict(orig=(final_o, 3, res['da_v2']['rule_kmeans']['info']['status']), otsu=(f2, n2, s2),
                n_rej_otsu_adapt=int(ra.sum()))


def trad(method, cs, seed):
    torch.manual_seed(seed)
    if method == 'msp':
        g = torch.Generator().manual_seed(seed + 10000)
        XL = torch.as_tensor(cs.X_src[cs.lab_idx]); YL = torch.as_tensor(cs.y_src[cs.lab_idx])
        ci = [torch.where(YL == c)[0] for c in (0, 1)]
        enc, head = FB.FeatEnc(XL.shape[1]), torch.nn.Linear(64, 2)
        opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
        for _ in range(2000):
            b = torch.cat([ix[torch.randint(len(ix), (16,), generator=g)] for ix in ci])
            loss = F.cross_entropy(head(enc(XL[b])), YL[b]); opt.zero_grad(); loss.backward(); opt.step()
        enc.eval()
        with torch.no_grad():
            def sc(X):
                z = enc(torch.as_tensor(X)); p = F.softmax(head(z), 1)
                return z.double().numpy(), 1 - p.max(1).values.double().numpy(), p.argmax(1).numpy()
            _, sl, _ = sc(cs.X_src[cs.lab_idx]); za, sa, _ = sc(cs.X_adapt); ze, se, pe = sc(cs.X_eval)
        thr = np.percentile(sl, 95)                      # = max softmax below its 5th percentile
        orig = FB._k3(za, sa > thr, ze, se > thr, pe, seed)
    else:
        from sklearn.covariance import LedoitWolf
        XL, YL = cs.X_src[cs.lab_idx].astype(np.float64), cs.y_src[cs.lab_idx]
        mu = np.stack([XL[YL == c].mean(0) for c in (0, 1)])
        P = LedoitWolf().fit(np.concatenate([XL[YL == c] - mu[c] for c in (0, 1)])).precision_

        def sc(X):
            X = X.astype(np.float64)
            d = np.stack([np.einsum('ij,jk,ik->i', X - m, P, X - m) for m in mu], 1)
            return d.min(1), d.argmin(1)
        sl, _ = sc(XL); sa, _ = sc(cs.X_adapt); se, pe = sc(cs.X_eval)
        za, ze = cs.X_adapt, cs.X_eval
        thr = np.percentile(sl, 95)
        orig = FB._k3(za, sa > thr, ze, se > thr, pe, seed)
    ra, re = _otsu_rej(sa, se)
    return dict(orig=orig, otsu=FB._k3(za, ra, ze, re, pe, seed), n_rej_otsu_adapt=int(ra.sum()))


METHODS = ('osbp', 'dann', 'ovanet', 'msp', 'maha')


def run_one(method, sp, task, seed):
    FB.patch()
    torch.set_num_threads(1)
    cs = FB.load_cs(sp, task)
    t0 = time.time()
    r = (trad if method in ('msp', 'maha') else deep)(method, cs, seed)
    out = dict(method=method, split=sp, task=task, seed=seed, seconds=time.time() - t0, n_rej_otsu_adapt=r['n_rej_otsu_adapt'])
    for rule in ('orig', 'otsu'):
        f, n, s = r[rule]
        ev = EV.evaluate_final(f, cs.y_eval, cs.known, cs.unknown, int(n), str(s))
        out[rule] = {k: float(ev[k]) for k in EV.METRICS}
    return out
