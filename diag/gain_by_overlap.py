"""Is the gain of an aligned model limited to test peptides that were in the alignment data? (extra analysis for G1; uses saved predictions)

Every natural test set is divided into peptides that occur in the UniRef50 pairs used for alignment ("seen") and the others ("new"). AUC inside each
part, for parts with at least 15 positives and 15 negatives; difference on the same peptides, averaged over all finished runs of a split.
  python -m diag.gain_by_overlap B1 B0
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import BENCH, DATA, Q10_NAT_CLS, RESULTS

a, b = sys.argv[1:3]
pairs = set()
for f in sorted((DATA / "pairs_raw").rglob("*.parquet")):
    pairs |= set(pd.read_parquet(f, columns=["Reference sequence"])["Reference sequence"])
print("sequences in the pairs", len(pairs))
rows = []
for d in Q10_NAT_CLS:
    seen = pd.read_csv(BENCH / d / "fasta.csv")["feature"].astype(str).isin(pairs).to_numpy()
    for k in range(5):
        for folder in ("runs", "repeats/r1", "repeats/r2"):
            f = [RESULTS / folder / m / f"{d}__{k}.npz" for m in (a, b)]
            if not all(x.exists() for x in f):
                continue
            x, y = map(np.load, f)
            assert (x["test_row"] == y["test_row"]).all()
            s, t = seen[x["test_row"]], x["test_true"]
            for name, at in (("seen", s), ("new", ~s)):
                if min(t[at].sum(), (1 - t[at]).sum()) >= 15:
                    rows.append({"dataset": d, "part": name, "fold": k, "run": folder, "peptides": int(at.sum()), "positive": t[at].mean(),
                                 a: 100 * roc_auc_score(t[at], x["test_score"][at]), b: 100 * roc_auc_score(t[at], y["test_score"][at])})
t = pd.DataFrame(rows)
t["gain"] = t[a] - t[b]
s = t.groupby(["part", "dataset", "fold"])[["peptides", "positive", a, b, "gain"]].mean().reset_index()
g = s.groupby(["part", "dataset"]).agg(splits=("fold", "size"), peptides=("peptides", "mean"), positive=("positive", "mean"), **{a: (a, "mean"), b: (b, "mean")},
                                       gain=("gain", "mean"), sd=("gain", lambda v: v.std(ddof=0)), better=("gain", lambda v: int((v > 0).sum())))
print(g.round(2).to_string())
print("mean gain over data sets", g.groupby("part")["gain"].mean().round(2).to_dict(), "runs used", len(t) // 2)
