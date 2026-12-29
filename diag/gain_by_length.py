"""Does the gain of one model over another depend on peptide length? (extra analysis; uses the saved test predictions)

AUC inside each length class, for every data set and split that has at least 15 positives and 15 negatives in that class; the difference is
taken on the same molecules, then averaged over splits and data sets.
  python -m diag.gain_by_length B1 B0 [--all]     quick subset, or all 22 natural classification sets
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import BENCH, NAT_CLS, Q10_NAT_CLS, RESULTS

a, b = sys.argv[1:3]
rows = []
for d in NAT_CLS if "--all" in sys.argv else Q10_NAT_CLS:
    n = pd.read_csv(BENCH / d / "fasta.csv")["feature"].astype(str).str.len().to_numpy()
    for k in range(5):
        x, y = (np.load(RESULTS / f"runs/{m}/{d}__{k}.npz") for m in (a, b))
        assert (x["test_row"] == y["test_row"]).all()
        L, t = n[x["test_row"]], x["test_true"]
        for name, at in (("up to 10", L <= 10), ("11 to 20", (L > 10) & (L <= 20)), ("more than 20", L > 20)):
            if min(t[at].sum(), (1 - t[at]).sum()) >= 15:
                rows.append({"dataset": d, "length": name, "fold": k, "peptides": int(at.sum()), a: 100 * roc_auc_score(t[at], x["test_score"][at]), b: 100 * roc_auc_score(t[at], y["test_score"][at])})
t = pd.DataFrame(rows)
t["gain"] = t[a] - t[b]
g = t.groupby(["length", "dataset"]).agg(peptides=("peptides", "mean"), splits=("fold", "size"), **{a: (a, "mean"), b: (b, "mean")}, gain=("gain", "mean"), sd=("gain", lambda v: v.std(ddof=0)))
print(g.round(2).to_string())
print(g.groupby("length")["gain"].mean().round(2).to_dict())
print("sets better", {k: f'{int((v["gain"] > 0).sum())}/{len(v)}' for k, v in g.groupby("length")})
