"""Timing of P2 pretraining on synthetic windows of the real shape (3611 pretraining windows, 4 x 2048). No real data."""
import sys
import time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v40-cs')
import v40  # noqa: E402
import torch  # noqa: E402

nthr, steps = int(sys.argv[1]), int(sys.argv[2])
torch.set_num_threads(nthr)
W = v40.zn(np.random.default_rng(0).normal(0, 1, (3611, 4, 2048)).astype(np.float32))
t0 = time.time()
enc, curve = v40.pretrain_P2(W, 0, steps)
t1 = time.time()
v40.embed(enc, np.concatenate([W, W[:869]]))
t2 = time.time()
print(f'threads {nthr}: {steps} steps {t1 - t0:.1f}s ({(t1 - t0) / steps:.3f} s/step; 1500 steps ~ {(t1 - t0) / steps * 1500:.0f}s), embed 4480 windows {t2 - t1:.1f}s')
