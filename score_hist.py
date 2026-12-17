"""Descriptive: target-domain (T_adapt) unknown-score distributions, true known vs true unknown windows, for
OVANet (OVA unknown probability) and Mahalanobis distance, same-input (cmp-feat frozen code), 100 % -> 75 %,
6 splits, seed 0. Separability summarised by AUROC (labels used only here)."""
import sys, json
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/cmp-otsu')
import otsu_baselines as OB
from otsu_baselines import FB, BL, DC, CA, B2, v34
from sklearn.metrics import roc_auc_score
from sklearn.covariance import LedoitWolf

SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']


def scores(sp, task='75', seed=0):
    FB.patch(); OB.torch.set_num_threads(1)
    cs = FB.load_cs(sp, task)
    isk = np.isin(cs.y_adapt, cs.known)
    OB.REC['calls'] = []
    orig = BL.ova_decide
    BL.ova_decide = lambda C1, C2, f, thr=BL.OVA_THRESHOLD: (lambda o: (OB.REC['calls'].append(o[1].detach().double().cpu().numpy()), o)[1])(orig(C1, C2, f, thr))
    ob = DC.balanced_labels
    DC.balanced_labels = lambda rng, known, G, Rk, y: (ob(rng, known, G, Rk, y), np.asarray(cs.lab_idx, int))[1]
    try:
        res, art = BL.run_ovanet(CA.ovanet_bundle(cs), BL.BaseConfig(method='ovanet', steps=1500, warmup=0), seed, lambda m: None)
    finally:
        BL.ova_decide, DC.balanced_labels = orig, ob
    u = np.concatenate(OB.REC['calls']); nl, na = len(art['z_lab']), len(art['z_adapt'])
    s_ova = u[nl:nl + na]
    XL, YL = cs.X_src[cs.lab_idx].astype(float), cs.y_src[cs.lab_idx]
    mu = np.stack([XL[YL == c].mean(0) for c in (0, 1)])
    P = LedoitWolf().fit(np.concatenate([XL[YL == c] - mu[c] for c in (0, 1)])).precision_
    X = cs.X_adapt.astype(float)
    s_maha = np.stack([np.einsum('ij,jk,ik->i', X - m, P, X - m) for m in mu], 1).min(1)
    sl = np.stack([np.einsum('ij,jk,ik->i', XL - m, P, XL - m) for m in mu], 1).min(1)
    return dict(isk=isk, ova=s_ova, maha=s_maha, maha_src95=float(np.percentile(sl, 95)))


if __name__ == '__main__':
    out = {}
    for sp in SPL:
        r = scores(sp)
        out[sp] = {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in r.items()}
        print(sp, 'AUROC ova', round(roc_auc_score(~r['isk'], r['ova']), 3), 'maha', round(roc_auc_score(~r['isk'], r['maha']), 3), flush=True)
    json.dump(out, open('/projects/sandbox/cmp-otsu/score_hist.json', 'w'))
