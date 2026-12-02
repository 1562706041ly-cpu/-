# EXPLORATORY. V1: frozen E0' encoder features (the seed-0 CPU E0' run of .work/diag-explore, feats/E0p_*.npz; the encoder
# is NOT retrained) + an ETF-style head: MLP 64-128-128 onto K = 2 known + 3 unknown fixed ETF vectors (tau 0.2).
# Head training (encoder frozen): 300 steps CE of labelled source windows, then 700 steps with refreshes every 100 steps:
# gate score = max cos to the known centres (labelled z), threshold = Otsu on T_adapt scores, unlabelled windows
# (source rest + T_adapt) >= t -> pseudo known (L_ta, CE to arg-max centre), < t -> unknown group with the KL-relaxed
# balanced assignment over the 3 unknown ETF slots (L_unk), beta ramp 200 steps. No augmentation (features are fixed).
# usage: python v1_head.py  -> ../runs/v1_<split>.npz/.json
import sys, os, json
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
os.environ.setdefault('PUMP_DEVICE', 'cpu')
import numpy as np, torch, torch.nn.functional as F
import da_common as DC
import etf_da as E
from offline_rules import otsu
from sklearn.metrics import roc_auc_score
torch.set_num_threads(2)
SPLITS = ['C1_f1', 'C1_f3', 'C2_f1', 'C2_f3', 'C3_f1', 'C3_f3']
STEPS, REFRESH, RAMP, TAU = 1000, 100, 200, 0.2
WARM = int(os.environ.get('WARM', '300'))      # WARM=1000: CE-only head (ablation)
TAG = os.environ.get('TAG', 'v1')
FEATS = '/projects/sandbox/.work/diag-explore/feats'

for s in SPLITS:
    torch.manual_seed(0)
    z = np.load(f'{FEATS}/E0p_{s}.npz', allow_pickle=True)
    lab = z['lab_src']
    Fpool = np.concatenate([z['F_src'][lab], z['F_src'][~lab], z['F_ad']]).astype(np.float32)
    n_lab, N = int(lab.sum()), len(Fpool)
    is_ad = np.arange(N) >= n_lab + int((~lab).sum())
    yl = z['y_src'][lab]
    y_pos_EVAL_ONLY = np.concatenate([yl, z['y_src'][~lab], z['y_ad']])
    XA = torch.tensor(Fpool); ylt = torch.tensor(yl, dtype=torch.long)
    head = E.ETFHead(5, 128, 0)
    etf_np = DC.make_etf(5, 128, 0).astype(np.float64)
    opt = torch.optim.Adam(head.parameters(), 1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    gen = torch.Generator().manual_seed(10000)
    GRP = torch.full((N,), 2, dtype=torch.long); PCLS = torch.zeros(N, dtype=torch.long)
    QP = torch.zeros(N, 3); WP = torch.ones(N); HASQ = torch.zeros(N, dtype=torch.bool)
    rlog = []
    for step in range(STEPS):
        if step >= WARM and (step - WARM) % REFRESH == 0:
            head.eval()
            with torch.no_grad():
                zw = head(XA).double().numpy()
            mu = DC.class_centers(zw[:n_lab], yl, 2)
            sw, aw = DC.gate_scores(zw, mu)
            t = otsu(sw[is_ad])
            grp = np.where(sw >= t, 0, 1); grp[:n_lab] = 2
            U = np.where(grp == 1)[0]
            q = np.zeros((N, 3)); w = np.ones(N); has = np.zeros(N, bool)
            if len(U) >= DC.ASSIGN_MIN_N:
                a = DC.relaxed_balanced_assign(zw[U] @ etf_np[2:].T); q[U], w[U], has[U] = a['q'], a['w'], True
            GRP.copy_(torch.as_tensor(grp)); PCLS.copy_(torch.as_tensor(aw)); QP.copy_(torch.as_tensor(q, dtype=torch.float32))
            WP.copy_(torch.as_tensor(w, dtype=torch.float32)); HASQ.copy_(torch.as_tensor(has))
            kn = np.isin(y_pos_EVAL_ONLY, [0, 1])
            rlog.append(dict(step=step, t=t, ad_routed=[int((is_ad & (grp == g)).sum()) for g in (0, 1)],
                             auroc_head_ad_EVAL_ONLY=float(roc_auc_score(kn[is_ad], sw[is_ad]))))
        head.train()
        bl = torch.randint(0, n_lab, (32,), generator=gen); bu = torch.randint(n_lab, N, (96,), generator=gen)
        loss = F.cross_entropy(head.logits(head(XA[bl]), TAU), ylt[bl])
        if step >= WARM:
            beta = float(np.clip((step - WARM) / RAMP, 0, 1))
            lg = head.logits(head(XA[bu]), TAU)
            k = GRP[bu] == 0; u = (GRP[bu] == 1) & HASQ[bu]
            l_ta = F.cross_entropy(lg[k], PCLS[bu][k]) if k.any() else torch.zeros(())
            l_unk = E.unknown_loss('e4', lg[u], QP[bu][u], WP[bu][u], 2) if u.any() else torch.zeros(())
            loss = loss + beta * (l_ta + l_unk)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    head.eval()
    with torch.no_grad():
        Zs, Za, Ze = (head(torch.tensor(a, dtype=torch.float32)).double().numpy() for a in (z['F_src'], z['F_ad'], z['F_ev']))
    os.makedirs(f'{here}/../runs', exist_ok=True)
    np.savez_compressed(f'{here}/../runs/{TAG}_{s}.npz', F_src=z['F_src'], F_ad=z['F_ad'], F_ev=z['F_ev'], Z_src=Zs, Z_ad=Za, Z_ev=Ze,
                        y_src=z['y_src'], lab_src=lab, inst_src=z['inst_src'], rec_src=z['rec_src'], y_ad=z['y_ad'], rec_ad=z['rec_ad'],
                        y_ev=z['y_ev'], rec_ev=z['rec_ev'], raw_V_native=z['raw_V_native'])
    json.dump(dict(refresh=rlog), open(f'{here}/../runs/{TAG}_{s}.json', 'w'), indent=1, default=float)
    print(s, 'last refresh', rlog[-1] if rlog else None, flush=True)
