# EXPLORATORY (rescreen copy: seed argument added, output feats/E0p_<split>_s<seed>.npz). Re-create the E0' module state (same CLI args), load the final encoder checkpoint and save
# encoder features (64-d, standardised exactly like FL_norm/FU_norm/FV_norm in m2_paderborn_kr.run) for
# labelled source, unlabelled source, T_adapt and T_eval windows, with labels, recording ids and the native E0' prediction.
# usage: python extract_e0p.py C1 1
import sys, os, json
c, f = sys.argv[1], sys.argv[2]
sd = sys.argv[3] if len(sys.argv) > 3 else '0'
tag = f'X_E0p_{c}_f{f}_seed{sd}'
here = os.path.dirname(os.path.abspath(__file__))
sys.argv = ['m2_paderborn_kr.py', '--data', f'/projects/sandbox/data-v2-work/out_v2/motor2_100_ch1245_{c}_fold{f}.npz',
            '--known', '0,1', '--unknown', '2,3,4', '--steps', '1500', '--warmup', '300', '--sup-steps', '600', '--device', 'cpu',
            '--k-score', 'denergy', '--energy-T', '0.05', '--unk-init', 'kr', '--known-subcenters', '2', '--guard-expand', '0.2',
            '--label-balance-key', 'train_installation', '--label-record-key', 'train_measurement',
            '--record-key', 'train_installation', '--refresh-every', '300', '--gate-gamma', '2', '--input', 'spec', '--norm', 'window',
            '--mode', 'generic', '--contrast', 'plain', '--vmd-bank', 'none', '--known-guard', '0.4', '--guard-group-key', 'train_installation',
            '--use-adapt', '--eval-part', 'T_eval', '--tag', tag, '--seeds', sd]
sys.path.insert(0, here)
import numpy as np, torch
import m2_paderborn_kr as M

out = os.path.join(here, 'runs_paderborn', tag)
res = json.load(open(os.path.join(out, 'results_exp2.json')))[f'PADERBORN_seed{sd}']
ck = torch.load(os.path.join(out, f'm2_PADERBORN_seed{sd}.pt'), map_location='cpu', weights_only=False)
enc = M.make_encoder(); enc.load_state_dict(ck['encoder'])
F_tr = M.get_features(enc, M.XTR)          # source rows then T_adapt rows
F_ev = M.get_features(enc, M.XV)           # T_eval
mean_f, std_f = F_tr.mean(0, keepdims=True), F_tr.std(0, keepdims=True) + 1e-8
Ftr, Fev = (F_tr - mean_f) / std_f, (F_ev - mean_f) / std_f
lab = np.array(res['labeled_idx'])
pred = np.load(os.path.join(out, f'pred_PADERBORN_seed{sd}.npz'), allow_pickle=True)
fg = np.load(os.path.join(out, f'feat_gcd_PADERBORN_seed{sd}.npz'))
chk = float(np.abs(fg['FV'] - Fev).max())
print('max |FV(saved) - FV(recomputed)| =', chk)
N = M.N_SRC
is_lab = np.zeros(len(M.YTR), bool); is_lab[lab] = True
np.savez_compressed(os.path.join(here, '..', 'feats', f'E0p_{c}_f{f}_s{sd}.npz'),
                    F_src=Ftr[:N], y_src=M.YTR[:N], lab_src=is_lab[:N],
                    inst_src=M.META_TR['train_installation'][:N], rec_src=M.META_TR['train_recording'][:N],
                    F_ad=Ftr[N:], y_ad=M.YTR[N:], rec_ad=M.META_TR['train_recording'][N:],
                    F_ev=Fev, y_ev=M.YV, rec_ev=M.META_V['val_recording'],
                    raw_V_native=pred['raw_V'], yv_native=pred['yv'], feat_check=chk,
                    H_native=res['openset']['V']['H'])
print('saved', c, f, 'H_native', res['openset']['V'])
