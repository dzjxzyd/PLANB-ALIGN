"""Can knowledge of natural sequences help on modified peptides? (extra analysis after the final report)

nc-cpp_pampa, the benchmark's five ecfp splits, three training seeds per split. Compared on the same test molecules:
  random forest on ECFP6 (the benchmark's own settings), the SMILES encoder without pretraining (B0-scratch), pretrained (B0) and aligned (B1, B1-noRet),
  PepBERT on the natural-analogue sequence (fasta.csv; it cannot see a modification) with (P) and without (P-scratch) pretraining,
  and the average of two models' predictions, which improves only as far as the two know different things.
Runs come from results/runs, results/repeats/r1 and r2, and results/extra/s0 to s2 (scripts/premise.sh).   -> results/modified_premise.csv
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
from scipy.stats import spearmanr

from paths import BENCH, RESULTS

D = "nc-cpp_pampa"
Y = pd.read_csv(BENCH / D / "label.csv")["feature"].to_numpy()
SPLIT = json.loads((BENCH / D / "ecfp_split.json").read_text())


def forest(job):
    fold, seed = job
    f = RESULTS / f"extra/rf/{D}__{fold}__{seed}.npy"
    if not f.exists():
        from sklearn.ensemble import RandomForestRegressor
        x = np.load(BENCH / D / "ecfp6.npz")["data"]  # the file that the benchmark's own runner reads; scikit-learn's default settings, as there
        s = SPLIT[f"seed_{fold}"]
        p = RandomForestRegressor(random_state=42 + fold + 100 * seed).fit(x[s["train"]], Y[s["train"]]).predict(x[s["test"]])
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, p)
    return job, np.load(f)


def main():
    pred = {}
    with ProcessPoolExecutor(5) as ex:
        for (fold, seed), p in ex.map(forest, [(f, s) for f in range(5) for s in range(3)]):
            pred["RF", fold, seed] = p
    if "--forest-only" in sys.argv:
        print([round(float(np.abs(Y[SPLIT[f"seed_{f}"]["test"]] - pred["RF", f, 0]).mean()), 4) for f in range(5)])
        return
    for m in ("B0-scratch", "B0", "B1", "B1-noRet", "P-scratch", "P"):
        for s in range(3):
            folder = RESULTS / (f"extra/s{s}" if m in ("P", "P-scratch", "B0-scratch") else ("runs", "repeats/r1", "repeats/r2")[s]) / m
            for f in range(5):
                z = np.load(folder / f"{D}__{f}.npz")
                assert (z["test_row"] == np.array(SPLIT[f"seed_{f}"]["test"])).all()
                pred[m, f, s] = z["test_score"]
    models = list(dict.fromkeys(k[0] for k in pred))
    pairs = [(a, None) for a in models] + [("RF", "RF"), ("B0", "B0"), ("B1", "B1"), ("P", "P")] + [("RF", m) for m in models[1:]] + [("B0", "P"), ("B1", "P"), ("B1-noRet", "P"), ("B0", "B1")]
    rows = []
    for a, b in pairs:
        for f in range(5):
            y = Y[SPLIT[f"seed_{f}"]["test"]]
            for s in range(3):
                p = pred[a, f, s] if b is None else (pred[a, f, s] + pred[b, f, (s + 1) % 3 if a == b else s]) / 2  # same model twice: two different seeds
                rows.append({"model": a if b is None else f"{a} + {b}", "fold": f, "seed": s, "mae": np.abs(y - p).mean(), "r2": 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), "spearman": spearmanr(y, p)[0]})
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "modified_premise.csv", index=False)
    g = t.groupby(["model", "fold"], sort=False)[["mae", "r2", "spearman"]].mean()
    base = g["mae"].unstack(0)
    out = g.groupby("model", sort=False).agg(mae=("mae", "mean"), sd=("mae", lambda v: v.std(ddof=0)), r2=("r2", "mean"), spearman=("spearman", "mean"))
    for ref in ("RF", "B0", "P"):
        d = base.sub(base[ref], axis=0)
        out[f"minus {ref}"] = [f"{d[m].mean():+.3f}±{d[m].std(ddof=0):.3f} ({int((d[m] < 0).sum())}/5)" for m in out.index]
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
