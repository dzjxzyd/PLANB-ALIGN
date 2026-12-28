"""PepBERT vectors h_a of all paired sequences, FP32 forward, stored as float16: data/pairs/ha.npy (N, 320)."""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import pepbert
from paths import DATA

d = DATA / "pairs"
seq, n = np.load(d / "seq.npy"), np.load(d / "len.npy")
model = pepbert.load_pepbert().cuda().eval()
order = np.argsort(n, kind="stable")
out = np.zeros((len(seq), pepbert.DIM), np.float16)
t0 = time.time()
with torch.no_grad():
    for i in range(0, len(seq), 8192):
        idx = order[i:i + 8192]
        ids = pepbert.ids_from_codes(torch.from_numpy(seq[idx, :n[idx].max()]).cuda())
        out[idx] = pepbert.pooled(model, ids).half().cpu().numpy()
assert np.isfinite(out).all()
# the same vectors as from the string route used by the evaluation and the tests
some = np.random.default_rng(0).choice(len(seq), 2000, replace=False)
ref = pepbert.embed(model, [bytes(seq[j, :n[j]]).decode() for j in some])
print("largest difference to the string route:", float((torch.from_numpy(out[some]).float() - ref.float()).abs().max()))
np.save(d / "ha.npy", out)
print("vectors", out.shape, "norm mean %.2f" % np.linalg.norm(out[some].astype(np.float32), axis=1).mean(), "largest entry %.1f" % np.abs(out).max(), f"{time.time()-t0:.0f}s")
