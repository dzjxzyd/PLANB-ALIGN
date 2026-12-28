"""How much of a difference between two models is training noise? (extra check for G1)

Every split of the quick subset was run three times: once with the protocol's seed (results/runs) and twice with other seeds (results/repeats/r1, r2).
Per split the three runs are averaged, then the paired difference over the five splits is taken as in collect.py.
  python -m eval.repeats [--runs 3]      -> results/repeats.csv and a Markdown table; data sets that are not complete yet are left out
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import Q10, Q10_NAT_CLS, Q10_NC, RESULTS, is_regression

ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=int, default=3)
n = ap.parse_args().runs
MODELS, FOLDERS = ["B0", "B1", "B1-noRet"], ["runs", "repeats/r1", "repeats/r2"][:n]
rows = []
for m in MODELS:
    for r, folder in enumerate(FOLDERS):
        for f in (RESULTS / folder / m).glob("*.json"):
            x = json.loads(f.read_text())
            rows.append({"model": m, "run": r, "dataset": x["dataset"], "fold": x["fold_seed"], "run_seed": x["run_seed"],
                         "value": x["test"]["mae"] if is_regression(x["dataset"]) else 100 * x["test"]["roc-auc"]})
t = pd.DataFrame(rows)
t.to_csv(RESULTS / "repeats.csv", index=False)
w = t.pivot_table(index=["dataset", "fold"], columns=["model", "run"], values="value")
done = [d for d in Q10 if d in w.index.get_level_values(0) and w.loc[d].shape == (5, len(MODELS) * n) and w.loc[d].notna().all(axis=None)]
mean = w.T.groupby(level="model").mean().T.loc[done]            # per split, average of the runs
noise = np.sqrt(w.T.groupby(level="model").var(ddof=1).T.loc[done])  # spread between runs of the same split
fmt = lambda d, v, s="": format(v, s + (".3f" if d in Q10 and is_regression(d) else ".2f"))
print(f"{n} runs per split. Difference = paired over the five splits (mean ± sd, splits better)\n")
print("| data set | " + " | ".join(MODELS) + " | spread between runs of one split | B1 - B0 | B1-noRet - B0 | B1 - B1-noRet |\n|" + "---|" * 8)
groups = [("mean of the 5 natural sets", Q10_NAT_CLS), ("mean of the 2 non-canonical sets", Q10_NC[:2])]
for d in done + [g for g, s in groups if set(s) <= set(done)]:
    x = mean.loc[d] if d in done else mean.loc[dict(groups)[d]].groupby("fold").mean()
    sign = -1 if d in done and is_regression(d) else 1
    cells = [fmt(d, x[m].mean()) for m in MODELS] + [fmt(d, noise.loc[d].to_numpy().mean()) if d in done else ""]
    for a, b in (("B1", "B0"), ("B1-noRet", "B0"), ("B1", "B1-noRet")):
        v = x[a] - x[b]
        cells.append(f"{fmt(d, v.mean(), '+')}±{fmt(d, v.std(ddof=0))} ({int((sign * v > 0).sum())}/5)")
    print(f"| {d} | " + " | ".join(cells) + " |")
