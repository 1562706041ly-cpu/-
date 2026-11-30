"""Hyper-parameter selection on SOURCE-ONLY pseudo-target splits (A2.1 section 7).

  python select_hparams_etf.py --which e4      --data-dir <splits_da_v2> --vmd-bank <pool bank> --out-dir .
  python select_hparams_etf.py --which trailer --data-dir <splits_da_v2> --out-dir .

Eight pseudo splits: C1, C2 x fold1, fold3 x r in (0, 1). Only the TRAIN arrays of these four files are read
(da_common.bundle_from_pseudo); X_val and every val_* field are never touched. Every (grid point, pseudo split)
result is cached as one json, so the script can be stopped and restarted. Technical failures raise (no silent skip).
Writes hparams_E4.json / hparams_TRAILER.json; the choice is frozen afterwards and is never revisited.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def split_files(data_dir, prefix='motor2_100_ch1245', combos=('C1', 'C2'), folds=(1, 3)):
    """Explicit names only (no globbing): the main-split T_eval rows are never reachable from here."""
    return [(f'{c}_f{f}', Path(data_dir) / f'{prefix}_{c}_fold{f}.npz') for c in combos for f in folds]


def metric_of(res):
    """Mean per-class recall of the known classes on the pseudo T_eval (rejected windows count as wrong)."""
    return float(res['openset']['V']['known_recall_mean'])


def run_signature(which, hp, steps, smoke_steps, seed, vmd, code):
    """sha256 of everything that decides a cached metric: method, grid point, effective step count, smoke flag, seed,
    VMD bank hash and the sha256 of every top-level .py file. A cache entry is reused only when this matches."""
    doc = dict(which=which, hparams=hp, steps=int(smoke_steps if smoke_steps > 0 else steps), smoke=bool(smoke_steps > 0), seed=int(seed),
               vmd_bank_sha256=None if vmd is None else vmd.sha256, code_sha256=code)
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode('utf-8')).hexdigest()


def run_selection(which, files, out_dir, cache_dir, steps=1500, smoke_steps=0, vmd=None, seed=0, device='cuda', log=print):
    import da_common as DC
    import numpy as np
    grid = DC.e4_grid() if which == 'e4' else [dict(tau=t) for t in DC.TRAILER_TAUS]
    cache_dir = Path(cache_dir) / which
    cache_dir.mkdir(parents=True, exist_ok=True)
    code = DC.code_hashes(HERE)
    per_point = []
    for gi, hp in enumerate(grid):
        vals = {}
        sig = run_signature(which, hp, steps, smoke_steps, seed, vmd, code)
        for name, path in files:
            for r in (0, 1):
                tag = f'{name}_r{r}'
                cf = cache_dir / f'g{gi:02d}_{tag}.json'
                if cf.exists():
                    ent = json.loads(cf.read_text(encoding='utf-8'))
                    if ent.get('signature') != sig:
                        raise RuntimeError(f'stale or foreign cache entry {cf} (steps/smoke/seed/VMD bank/code differ from this run; '
                                           f'entry steps={ent.get("steps")} smoke={ent.get("smoke")}). Use a fresh --cache-dir or delete the cache.')
                    vals[tag] = ent['metric']
                    continue
                t0 = time.time()
                bundle = DC.bundle_from_pseudo(path, r, need_pool=(which == 'e4'))
                if which == 'e4':
                    import etf_da
                    cfg = (etf_da.EtfConfig.smoke('e4', smoke_steps, **hp) if smoke_steps > 0
                           else etf_da.EtfConfig(method='e4', steps=steps, **hp))
                    res, _ = etf_da.run_etf(bundle, cfg, seed, vmd, log=lambda *_: None)
                else:
                    import baselines_da1
                    ns = SimpleNamespace(steps=steps, smoke_steps=smoke_steps, device=device)
                    res, _ = baselines_da1.run_baseline('trailer', bundle, ns, dict(hp), seed, None)
                m = metric_of(res)
                if not np.isfinite(m):
                    raise FloatingPointError(f'non-finite selection metric at grid point {gi} split {tag}')
                cf.write_text(json.dumps(dict(grid_index=gi, hparams=hp, split=tag, metric=m, seconds=time.time() - t0,
                                              signature=sig, steps=(smoke_steps if smoke_steps > 0 else steps), smoke=bool(smoke_steps > 0),
                                              n_eval=res['n_val'], n_labeled=res['n_labeled'])), encoding='utf-8')
                vals[tag] = m
                log(f'[select {which}] g{gi:02d} {hp} {tag}: known_recall_mean={m:.4f} ({time.time() - t0:.0f}s)')
        per_point.append(vals)
    scores = [float(np.mean(list(v.values()))) for v in per_point]
    best = DC.select_best(scores, tol=0.01)
    out = dict(method=which.upper(), smoke=bool(smoke_steps > 0), steps=(smoke_steps if smoke_steps > 0 else steps), seed=seed,
               selected_index=best, selected=grid[best], grid=grid, scores=scores, per_split=per_point,
               n_pseudo_splits=len(per_point[0]),
               rule='highest mean known-class recall; lowest index within 0.01 of the maximum',
               known_property='pseudo targets have no unknown windows, so smaller quantiles (more accepted) are favoured',
               vmd_bank_sha256=None if vmd is None else vmd.sha256, code_sha256=DC.code_hashes(HERE))
    path = Path(out_dir) / ('hparams_E4.json' if which == 'e4' else 'hparams_TRAILER.json')
    path.write_text(json.dumps(out, indent=1), encoding='utf-8')
    log(f'[select {which}] selected index {best}: {grid[best]} (scores {np.round(scores, 4).tolist()}) -> {path}')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--which', choices=['e4', 'trailer'], required=True)
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--out-dir', default=str(HERE))
    ap.add_argument('--cache-dir', default=None)
    ap.add_argument('--vmd-bank', default=None)
    ap.add_argument('--vmd-sha-prefix', default=None)
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--smoke-steps', type=int, default=0)
    ap.add_argument('--device', default=os.environ.get('PUMP_DEVICE', 'cuda'))
    ap.add_argument('--prefix', default='motor2_100_ch1245')
    a = ap.parse_args(argv)
    os.environ['PUMP_DEVICE'] = a.device
    vmd = None
    if a.which == 'e4':
        if not a.vmd_bank:
            raise SystemExit('--vmd-bank is required for --which e4')
        import etf_da
        vmd = etf_da.VmdBank(a.vmd_bank, a.vmd_sha_prefix)
    files = split_files(a.data_dir, a.prefix)
    for name, p in files:
        if not p.exists():
            raise SystemExit(f'missing split file {p}')
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    run_selection(a.which, files, a.out_dir, a.cache_dir or Path(a.out_dir) / 'hparam_cache', a.steps, a.smoke_steps, vmd,
                  device=a.device)


if __name__ == '__main__':
    main()
