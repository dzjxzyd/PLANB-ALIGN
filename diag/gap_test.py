"""Why do the crossed probes lose so much? (extra analysis for question Q3)

Is it a simple offset between the two clouds of vectors, or is the information different? The 20,000 held-out natural pairs (no labels, no
benchmark data) are used to correct the vectors of the other encoder before the probe sees them:
  as is      no correction (row B-X)
  centred    subtract the mean vector of each encoder
  linear     ridge regression from one encoder's vectors to the other's
Same probes and same regularisation strengths as in eval/probe.py. For the 26 natural sets, 5 splits.
  python -m diag.gap_test B1 [jobs]      -> results/gap_test_<model>.csv
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score

from paths import BENCH, DATA, NAT_CLS, NAT_REG, NATURAL, Q10_NAT_CLS, RESULTS, RUNS, is_regression, split_type

HELD = DATA / "probe/{}/held_out_pairs.npz"


def held_out(tag):
    path = Path(str(HELD).format(tag))
    if path.exists():
        return
    import torch
    from diag.diagnostics import Diagnostics, encode, load_run
    enc, heads = load_run(RUNS / tag / "final")
    enc.eval()
    d = Diagnostics()
    with torch.no_grad():
        np.savez(path, a=heads.z_a(d.h_a).cpu().numpy(), s=heads.z_s(encode(enc, d.smiles)).cpu().numpy())


def one(job):
    tag, d, fold = job
    with np.load(str(HELD).format(tag)) as f:
        ref = {k: f[k] for k in "as"}
    with np.load(DATA / "probe" / tag / f"{d}.npz") as f:
        z = {k: f[k] for k in "as"}
    old = json.loads((RESULTS / "probe" / tag / f"{d}__{fold}.json").read_text())
    y = pd.read_csv(BENCH / d / "label.csv")["feature"].to_numpy()
    s = {k: np.array(v) for k, v in json.loads((BENCH / d / f"{split_type(d)}.json").read_text())[f"seed_{fold}"].items()}
    reg, out = is_regression(d), []
    score = lambda m, x: mean_absolute_error(y[s["test"]], m.predict(x)) if reg else 100 * roc_auc_score(y[s["test"]], m.predict_proba(x)[:, 1])
    for fit, other in ("as", "sa"):
        g = old[f"strength_{fit}"]
        m = (Ridge(alpha=g) if reg else LogisticRegression(C=g, max_iter=3000)).fit(z[fit][s["train"]], y[s["train"]])
        x = z[other][s["test"]]
        lin = Ridge(alpha=1.0).fit(ref[other], ref[fit])
        out.append({"dataset": d, "fold": fold, "fitted_on": {"a": "letters", "s": "SMILES"}[fit], "same_encoder": score(m, z[fit][s["test"]]), "as_is": score(m, x),
                    "centred": score(m, x - ref[other].mean(0) + ref[fit].mean(0)), "linear": score(m, lin.predict(x))})
        assert abs(out[-1]["as_is"] - old[f"{fit}_to_{other}"]) < (0.02 if reg else 0.5), (out[-1], old)  # the same probe as in eval/probe.py
    return out


if __name__ == "__main__":
    tag = sys.argv[1]
    held_out(tag)
    with np.load(str(HELD).format(tag)) as f:
        a, s = f["a"], f["s"]
    k = np.arange(len(a)) < 10000  # map fitted on one half of the pairs, checked on the other half
    m = Ridge(alpha=1.0).fit(s[k], a[k])
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    print("same pair, held-out: cosine %.3f as is, %.3f after centring, %.3f after the linear map; length of the difference of the two means %.3f"
          % ((a * s).sum(1)[~k].mean(), (unit(a - a[k].mean(0)) * unit(s - s[k].mean(0))).sum(1)[~k].mean(), (unit(m.predict(s[~k])) * a[~k]).sum(1).mean(), np.linalg.norm(a.mean(0) - s.mean(0))))
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 8) as ex:
        t = pd.DataFrame([r for x in ex.map(one, [(tag, d, f) for d in sorted(NATURAL, key=lambda d: -(BENCH / d / "label.csv").stat().st_size) for f in range(5)]) for r in x])
    t.to_csv(RESULTS / f"gap_test_{tag}.csv", index=False)
    cols = ["same_encoder", "as_is", "centred", "linear"]
    for name, sets in (("22 classification sets", NAT_CLS), ("the 5 of Q10", Q10_NAT_CLS), ("4 regression sets", NAT_REG)):
        print(name + "\n" + t[t["dataset"].isin(sets)].groupby(["fitted_on", "dataset"])[cols].mean().groupby("fitted_on").mean().round(3).to_string())
