"""cmp-pu-v1 runner: one baseline (ovanet, dcc, placlm) x one Paderborn split x one seed -> runs_pu/<tag>/pred_cmp.npz.

  python cmp_run_pu.py --method dcc --data <folder with pool_pu_f16.npy> --split P1_folda --seed 0 --tag PU_DCC_P1_folda_s0
Configs = cmp_v1 (OVANet) / cmp_v2 (DCC, PLA-CLM) unchanged; only the unknown k for the k-means rule = 2 (true number).
"""
import argparse, json, os, platform, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument('--method', required=True, choices=['ovanet', 'dcc', 'placlm'])
ap.add_argument('--data', required=True)
ap.add_argument('--split', required=True, choices=['P1_folda', 'P1_foldb', 'P2_folda', 'P2_foldb'])
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--device', default=os.environ.get('PUMP_DEVICE', 'cuda'))
ap.add_argument('--smoke-steps', type=int, default=0)
ap.add_argument('--out-root', default=str(HERE / 'runs_pu'))
args = ap.parse_args()
os.environ['PUMP_DEVICE'] = args.device

import numpy as np                       # noqa: E402
import cs_adapter as CA                  # noqa: E402
import pu_adapter as PA                  # noqa: E402

K_UNK = 2


def log(m):
    print(m, flush=True)


def run_ovanet(cs):
    import baselines_da1 as BL
    import da_common as DC
    BL.OVA_KMEANS_K = K_UNK
    orig = DC.balanced_labels

    def patched(rng, known, G, Rk, y_src):
        orig(rng, known, G, Rk, y_src)
        return np.asarray(cs.lab_idx, dtype=int)
    DC.balanced_labels = patched
    bundle = CA.ovanet_bundle(cs)
    cfg = BL.BaseConfig.smoke('ovanet', args.smoke_steps) if args.smoke_steps > 0 else BL.BaseConfig(method='ovanet', steps=1500, warmup=0)
    res, art = BL.run_ovanet(bundle, cfg, args.seed, log)
    assert res['labeled_idx'] == cs.lab_idx.tolist()
    raw = np.asarray(art['raw_eval']['rule_kmeans'], np.int64)
    final = CA.raw_to_final(raw, 2, cs.known)
    extra = dict(n_adapt_rejected=res['da_v2']['n_adapt_rejected'], n_eval_rejected=res['da_v2']['n_eval_rejected'], steps=cfg.steps)
    return final, K_UNK, res['da_v2']['rule_kmeans']['info']['status'], extra, None


def run_new(cs, method):
    import baselines_cmp2 as B2
    import placlm_port as PL
    B2.K_UNK = K_UNK
    PL.K_UNK = K_UNK
    s = args.smoke_steps
    if method == 'dcc':
        c = B2.DccConfig()
        if s:
            c.warmup_steps, c.stage_size, c.stop_steps = max(2, s // 2), max(1, s // 4), s
        return B2.run_dcc(cs, args.seed, c, log)
    c = PL.PlaConfig()
    if s:
        c.steps = s
    return PL.run_placlm(cs, args.seed, c, log)


def main():
    t0 = time.time()
    out_dir = Path(args.out_root) / args.tag
    if (out_dir / 'pred_cmp.npz').exists():
        raise FileExistsError(f'{out_dir} already finished')
    import da_common as DC
    import torch
    torch.set_num_threads(max(1, min(2, int(os.environ.get('OMP_NUM_THREADS', '2')))))
    code = {p.name: DC.sha256_file(p) for p in sorted(HERE.glob('*.py'))}
    cs = PA.PuSplit(args.data, args.split)
    log(f'[data] {cs.summary()}')
    final, n_unk, status, extra, sec = run_ovanet(cs) if args.method == 'ovanet' else run_new(cs, args.method)
    secs = time.time() - t0
    extra = dict(extra or {}, seconds=secs)
    CA.write_pred(out_dir, cs, args.method, args.seed, final, n_unk, status, extra, sec)
    info = dict(method=args.method, tag=args.tag, split=args.split, seed=args.seed, smoke_steps=args.smoke_steps, device=args.device,
                seconds=secs, clu_status=status, code_sha256=code, python=sys.version, platform=platform.platform(),
                torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__,
                extra={k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in extra.items()})
    if torch.cuda.is_available() and args.device == 'cuda':
        info['gpu'] = torch.cuda.get_device_name(0)
        info['gpu_peak_mem_mb'] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    json.dump(info, open(out_dir / 'run_info.json', 'w', encoding='utf-8'), indent=1)
    log(f'[DONE] {args.tag} method={args.method} seconds={secs:.1f} n_eval_rejected={extra.get("n_eval_rejected")}')


if __name__ == '__main__':
    main()
