# EXPLORATORY (stage-1 alternatives). CPU, seed 0, Motor-2 100 % v2 splits. No VMD bank (not even the placeholder).
# usage: python s1.py v2|v3|e0chk C1 1      -> ../runs/<variant>_<C>_f<f>.npz (+ .json refresh log)
#  e0chk: E0' training only (600 supervised + 1500 contrastive steps), as an implementation check of this trainer.
#  v2   : 600 supervised + S1 (=600) contrastive steps (E0' objective; ETF head trained on DETACHED labelled features),
#         then 1500 - S1 (=900) steps of E4 stage 2 with the gate threshold = Otsu on T_adapt scores at every refresh,
#         contrastive E0' objective kept at weight GAMMA = 0.05.
#  v3   : as v2 but the E0' objective at full weight and proportion-based pseudo-labels (top r % of each Otsu side,
#         r ramps 30 % -> 70 % over the refreshes).
# Leakage: T_adapt labels (y_pos[is_ad]) and source-unlabelled labels only feed *_EVAL_ONLY diagnostics. T_eval is read
# once, after training (Bundle.load_eval).
import sys, os, json, time, math
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
os.environ.setdefault('PUMP_DEVICE', 'cpu')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import da_common as DC
import etf_da as E
from gpu_runtime import vectorized_aug
from offline_rules import otsu
from sklearn.metrics import roc_auc_score
torch.set_num_threads(int(os.environ.get('NT', '2')))

variant, c, f = sys.argv[1], sys.argv[2], sys.argv[3]
assert variant in ('v2', 'v3', 'e0chk')
seed = 0
path = f'/projects/sandbox/data-v2-work/out_v2/motor2_100_ch1245_{c}_fold{f}.npz'
KNOWN = [0, 1]
TAU_C, LAM, BS, NL = 0.1, 0.35, 128, 32                 # E0' (m2_paderborn_kr.py)
P = dict(shift=256, scale=0.2, noise=0.1, mask=0.10)    # E0' contrastive views = E4 STRONG_P
SUP_STEPS, CON_STEPS = 600, 1500
S1 = int(os.environ.get('S1', '600'))                   # contrastive-only steps before stage 2
REFRESH, RAMP, TAU_ETF, GAMMA = 100, 200, 0.2, 0.05
R0, R1 = 0.3, 0.7


def supcon(z, y, tau):                                   # copied from m2_paderborn_kr.py 628-633
    n = z.shape[0] // 2; sim = z @ z.T / tau; sim.fill_diagonal_(-1e9)
    ids = torch.arange(n, device=z.device).repeat(2) if y is None else y.repeat(2)
    pos = (ids[:, None] == ids[None]).float(); pos.fill_diagonal_(0)
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    return -((pos * logp).sum(1) / pos.sum(1).clamp(min=1)).mean()


@torch.no_grad()
def enc_feats(enc, X, bs=256):
    enc.eval()
    return torch.cat([enc(torch.as_tensor(X[i:i + bs])) for i in range(0, len(X), bs)]).double().numpy()


@torch.no_grad()
def head_strong(enc, head, X, bs=256):
    enc.eval(); head.eval()
    return torch.cat([head(enc(vectorized_aug(torch.as_tensor(X[i:i + bs]), P))) for i in range(0, len(X), bs)]).double().numpy()


def main():
    t0 = time.time()
    B = DC.bundle_from_npz(path, need_pool=False)
    d = np.load(path)
    part = d['val_part'].astype(int)
    rec_ad, rec_ev = d['val_recording'][part == 0].astype(str), d['val_recording'][part == 1].astype(str)
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    known = list(B.known)
    lab = DC.balanced_labels(rng, known, B.meta['train_installation'], B.meta['train_measurement'], B.y_src)
    X_all, y_all, N_src = B.X_all, B.y_all, B.n_src
    unl = np.setdiff1d(np.arange(len(X_all)), lab)
    gidx = np.concatenate([lab, unl]); n_lab, N = len(lab), len(gidx)
    yl_idx = np.array([known.index(v) for v in y_all[lab]])
    ylt = torch.tensor(yl_idx, dtype=torch.long)
    XA = torch.tensor(X_all[gidx])
    y_pos_EVAL_ONLY = y_all[gidx]
    is_ad = gidx >= N_src
    is_unl = np.arange(N) >= n_lab
    print(f'[s1] {variant} {c}_f{f} n_lab={n_lab} N={N} n_adapt={int(is_ad.sum())} S1={S1}', flush=True)

    mu_s, sd_s = E.spec_stats(X_all)
    enc = E.SpecEnc(X_all.shape[1], mu_s, sd_s)
    cls_head = nn.Linear(64, len(known))
    opt = torch.optim.Adam(list(enc.parameters()) + list(cls_head.parameters()), 1e-3, weight_decay=1e-4)
    XL = XA[:n_lab]
    for _ in range(SUP_STEPS):                            # E0' supervised pre-training
        enc.train()
        b = torch.randint(0, n_lab, (64,))
        opt.zero_grad()
        F.cross_entropy(cls_head(enc(vectorized_aug(XL[b], P))), ylt[b]).backward()
        opt.step()
    print(f'  sup done {time.time() - t0:.0f}s', flush=True)

    proj = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64))
    head = E.ETFHead(5, 128, 0)
    etf_np = DC.make_etf(5, 128, 0).astype(np.float64)
    opt = torch.optim.Adam(list(enc.parameters()) + list(proj.parameters()) + list(cls_head.parameters()) + list(head.parameters()),
                           1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CON_STEPS)
    batch_rng = torch.Generator().manual_seed(seed + 10000)
    GRP = torch.full((N,), DC.GROUP_UNCERTAIN, dtype=torch.long)
    PCLS = torch.zeros(N, dtype=torch.long)
    QP = torch.zeros(N, 3); WP = torch.ones(N); HASQ = torch.zeros(N, dtype=torch.bool)
    rlog = []
    n_ref_total = len(range(S1, CON_STEPS, REFRESH))

    def refresh(step):
        i_ref = len(rlog)
        r = R0 + (R1 - R0) * i_ref / max(1, n_ref_total - 1)
        with E.seeded(seed + 30000 + step):
            zw = E.embed(enc, head, XA, weak=True)
            zs = head_strong(enc, head, XA)
        fe = enc_feats(enc, XA)
        fe = (fe - fe.mean(0)) / (fe.std(0) + 1e-8)
        mu = DC.class_centers(zw[:n_lab], yl_idx, 2)
        s_w, arg_w = DC.gate_scores(zw, mu)
        s_s, arg_s = DC.gate_scores(zs, mu)
        t = otsu(s_w[is_ad])
        grp = np.full(N, DC.GROUP_UNCERTAIN, np.int64)
        if variant == 'v2':
            grp = DC.assign_groups(s_w, arg_w, s_s, arg_s, t, t)
        else:
            for dom in (is_ad, is_unl & ~is_ad):           # T_adapt and unlabelled source ranked separately, same t
                hi = np.where(dom & (s_w >= t))[0]; lo = np.where(dom & (s_w < t))[0]
                top = hi[np.argsort(-s_w[hi])][:int(math.ceil(r * len(hi)))]
                bot = lo[np.argsort(s_w[lo])][:int(math.ceil(r * len(lo)))]
                top = top[arg_s[top] == arg_w[top]]
                bot = bot[s_s[bot] < t]
                grp[top] = DC.GROUP_KNOWN; grp[bot] = DC.GROUP_UNKNOWN
        grp[:n_lab] = DC.GROUP_UNCERTAIN
        q_new = np.zeros((N, 3)); w_new = np.ones(N); has = np.zeros(N, bool)
        U = np.where(grp == DC.GROUP_UNKNOWN)[0]
        rec = dict(step=int(step), t=float(t), r=float(r) if variant == 'v3' else None)
        if len(U) >= DC.ASSIGN_MIN_N:
            a = DC.relaxed_balanced_assign(zw[U] @ etf_np[2:].T)
            q_new[U], w_new[U], has[U] = a['q'], a['w'], True
            rec['assign_hard_counts'] = np.bincount(a['q'].argmax(1), minlength=3).tolist()
        else:
            rec['skipped_assign_n'] = int(len(U))
        GRP.copy_(torch.as_tensor(grp)); PCLS.copy_(torch.as_tensor(arg_w))
        QP.copy_(torch.as_tensor(q_new, dtype=torch.float32)); WP.copy_(torch.as_tensor(w_new, dtype=torch.float32))
        HASQ.copy_(torch.as_tensor(has))
        # ---- diagnostics (labels: EVALUATION ONLY, never fed back)
        y = y_pos_EVAL_ONLY; kn = np.isin(y, KNOWN)
        mix = lambda m: {int(k): int((y[m] == k).sum()) for k in range(5) if (y[m] == k).any()}
        S = is_unl & ~is_ad
        mu_f = DC.class_centers(DC.l2n(fe[:n_lab]), yl_idx, 2)
        sf, _ = DC.gate_scores(fe, mu_f)
        rec.update(
            ad_routed=[int((is_ad & (grp == g)).sum()) for g in (0, 1, 2)], n_ad=int(is_ad.sum()),
            ad_true_known=int((is_ad & kn).sum()),
            src_routed=[int((S & (grp == g)).sum()) for g in (0, 1, 2)], n_src_unl=int(S.sum()),
            mixK_ad_EVAL_ONLY=mix(is_ad & (grp == 0)), mixU_ad_EVAL_ONLY=mix(is_ad & (grp == 1)),
            mixK_src_EVAL_ONLY=mix(S & (grp == 0)), mixU_src_EVAL_ONLY=mix(S & (grp == 1)),
            auroc_head_ad_EVAL_ONLY=float(roc_auc_score(kn[is_ad], s_w[is_ad])),
            auroc_enc_ad_EVAL_ONLY=float(roc_auc_score(kn[is_ad], sf[is_ad])),
            pcls_acc_ad_known_EVAL_ONLY=float((np.array(KNOWN)[arg_w[is_ad & kn]] == y[is_ad & kn]).mean()))
        rlog.append(rec)
        print('[REFRESH] ' + json.dumps(rec), flush=True)

    for step in range(CON_STEPS):
        stage2 = variant in ('v2', 'v3') and step >= S1
        if stage2 and (step - S1) % REFRESH == 0:
            refresh(step)
        enc.train(); proj.train(); head.train()
        bl = torch.randint(0, n_lab, (NL,), generator=batch_rng)
        bu = torch.randint(n_lab, N, (BS - NL,), generator=batch_rng)
        bpos = torch.cat([bl, bu])
        x = XA[bpos]
        f_all = enc(torch.cat([vectorized_aug(x, P), vectorized_aug(x, P)]))
        z = F.normalize(proj(f_all), dim=1)
        zl = torch.cat([z[:NL], z[BS:BS + NL]])
        l_e0 = (1 - LAM) * supcon(z, None, TAU_C) + LAM * supcon(zl, ylt[bl], TAU_C) + 0.5 * F.cross_entropy(cls_head(f_all[:NL]), ylt[bl])
        parts = dict(e0=float(l_e0.detach()))
        if not stage2:
            l_src = F.cross_entropy(head.logits(head(f_all[:NL].detach()), TAU_ETF), ylt[bl])
            loss = l_e0 + l_src
        else:
            l_src = F.cross_entropy(head.logits(head(f_all[:NL]), TAU_ETF), ylt[bl])
            beta = float(np.clip((step - S1) / RAMP, 0, 1))
            grp_b = GRP[bu]
            sel = (grp_b == DC.GROUP_KNOWN) | (grp_b == DC.GROUP_UNKNOWN)
            l_ta = l_unk = torch.zeros(())
            if sel.any():
                pos = bu[sel]
                lg = head.logits(head(enc(vectorized_aug(XA[pos], P))), TAU_ETF)
                is_k = GRP[pos] == DC.GROUP_KNOWN
                if is_k.any():
                    l_ta = F.cross_entropy(lg[is_k], PCLS[pos][is_k])
                is_u = (GRP[pos] == DC.GROUP_UNKNOWN) & HASQ[pos]
                if is_u.any():
                    l_unk = E.unknown_loss('e4', lg[is_u], QP[pos][is_u], WP[pos][is_u], 2)
            w_con = GAMMA if variant == 'v2' else 1.0
            loss = l_src + beta * (l_ta + l_unk) + w_con * l_e0
            parts.update(src=float(l_src.detach()), ta=float(l_ta.detach()), unk=float(l_unk.detach()), beta=beta)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at {step}: {parts}')
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if (step + 1) % 300 == 0:
            print(f'  step {step + 1} loss={float(loss.detach()):.3f} ' + ' '.join(f'{k}={v:.3f}' for k, v in parts.items()) + f' {time.time() - t0:.0f}s', flush=True)

    # ---- final features (no augmentation). Encoder features standardised like FL_norm/FU_norm in E0'.
    X_ev, y_ev = B.load_eval()                             # T_eval read here, once
    Fp = enc_feats(enc, X_all); Fv = enc_feats(enc, X_ev)
    m_, s_ = Fp.mean(0), Fp.std(0) + 1e-8
    Fp, Fv = (Fp - m_) / s_, (Fv - m_) / s_
    Zp = E.embed(enc, head, X_all); Zv = E.embed(enc, head, X_ev)
    lab_mask = np.zeros(N_src, bool); lab_mask[lab] = True
    os.makedirs(os.path.join(here, '..', 'runs'), exist_ok=True)
    tag = f'{variant}_{c}_f{f}'
    np.savez_compressed(os.path.join(here, '..', 'runs', tag + '.npz'),
                        F_src=Fp[:N_src], F_ad=Fp[N_src:], F_ev=Fv, Z_src=Zp[:N_src], Z_ad=Zp[N_src:], Z_ev=Zv,
                        y_src=B.y_src, lab_src=lab_mask, inst_src=B.meta['train_installation'], rec_src=B.meta['train_recording'],
                        y_ad=B.y_adapt, rec_ad=rec_ad, y_ev=y_ev, rec_ev=rec_ev)
    json.dump(dict(refresh=rlog, secs=time.time() - t0, S1=S1), open(os.path.join(here, '..', 'runs', tag + '.json'), 'w'), indent=1)
    print(f'[done] {tag} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
