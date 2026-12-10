"""Synthetic smoke test only (random data; checks program logic and shapes, no real data)."""
import sys
import time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v40-cs')
import v40  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
rng = np.random.default_rng(1)
ns, na, ne, D = 400, 250, 150, 222
cent = rng.normal(0, 1, (5, D))
ys = rng.choice([0, 1, 2, 3, 4], ns, p=[.3, .3, .14, .13, .13]); ya = rng.integers(0, 5, na); ye = rng.integers(0, 5, ne)
lab = np.isin(ys, [0, 1]) & (rng.random(ns) < 0.3)
mk = lambda y: cent[y] + rng.normal(0, 2, (len(y), D))
d = dict(Xs=mk(ys), Xa=mk(ya) + 0.5, Xe=mk(ye) + 0.5, ys=ys, lab=lab, ya=ya, ye=ye, known=[0, 1], unknown=[2, 3, 4])
for k in ('Xs', 'Xa', 'Xe'):
    d[k] = (d[k] - d[k].mean(0)) / d[k].std(0)
mkw = lambda y: v40.zn((rng.normal(0, 1, (len(y), 4, 2048)) * (1 + y[:, None, None])).astype(np.float32))
W = dict(s=mkw(ys), a=mkw(ya), e=mkw(ye))
t0 = time.time()
out, preds, emb = v40.run_arms(d, W, 0, steps1=20, steps2=20)
print('time', round(time.time() - t0, 1), out['t'])
for a in ('V1REPRO', 'P1', 'P1cat', 'P2', 'P2cat'):
    print(a, {m: round(v, 3) for m, v in out[a]['eval'].items() if isinstance(v, float)}, 'purity', round(out[a]['diag']['purity'], 3),
          'auroc', out[a]['diag']['auroc_e'], 'cos_same', round(out[a]['diag']['cos_same'], 3), preds[a].shape)
print('loss P1', out['P1_loss'][:2], out['P1_loss'][-2:], 'P2', out['P2_loss'][:2], out['P2_loss'][-2:])
print({a: [z.shape for z in Z] for a, Z in emb.items()})
# determinism: same seed -> same P2 embedding
e1, _ = v40.pretrain_P2(np.concatenate([W['s'], W['a']])[:300], 3, 5)
e2, _ = v40.pretrain_P2(np.concatenate([W['s'], W['a']])[:300], 3, 5)
print('P2 deterministic', np.array_equal(v40.embed(e1, W['e']), v40.embed(e2, W['e'])))
# concat block norms
S3 = v40.concat(v40.v33.deshift(d['Xs'], d['Xa'], d['Xe']), v40.ztilde(*emb['P1']))
print('concat norms', [float(np.abs(np.linalg.norm(s, axis=1) - 1).max()) for s in S3], 'dim', S3[0].shape[1])
print('SMOKE OK')
