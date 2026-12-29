"""Tables of the experiment with residue vectors (eval/run_residue.py), nc-cpp_pampa.

ecfp_split    the benchmark's split, similar molecules kept together: compared with PepBERT on letters only
random_split  also from the benchmark; most test molecules share their natural-analogue sequence with training molecules. "within a sequence" looks only at test
              molecules that share a sequence: the mean of each sequence is taken off labels and predictions, what is left is the effect of the modification.
              A model that reads letters only predicts zero there.
  python -m diag.residue_report           -> results/residue_summary.csv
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
SEQ = pd.read_csv(BENCH / D / "fasta.csv")["feature"].astype(str).to_numpy()
SPLIT = {s: json.loads((BENCH / D / f"{s}.json").read_text()) for s in ("ecfp_split", "random_split")}


def forest(job):
    split, fold, seed = job
    f = RESULTS / f"extra/rf/{D}__{fold}__{seed}.npy" if split == "ecfp_split" else RESULTS / f"extra/rf_{split}/{D}__{fold}__{seed}.npy"
    if not f.exists():
        from sklearn.ensemble import RandomForestRegressor
        x, s = np.load(BENCH / D / "ecfp6.npz")["data"], SPLIT[split][f"seed_{fold}"]
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, RandomForestRegressor(random_state=42 + fold + 100 * seed).fit(x[s["train"]], Y[s["train"]]).predict(x[s["test"]]))
    return job, np.load(f)


def scores(split, fold, p):
    t = np.array(SPLIT[split][f"seed_{fold}"]["test"])
    y, q = Y[t], pd.Series(SEQ[t])
    out = {"mae": np.abs(y - p).mean(), "r2": 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), "spearman": spearmanr(y, p)[0]}
    many = q.duplicated(keep=False).to_numpy()
    centred = [pd.Series(v[many]) - pd.Series(v[many]).groupby(q[many].to_numpy()).transform("mean") for v in (y, p)]
    out["within_r"] = 0.0 if centred[1].abs().max() < 1e-4 else np.corrcoef(*centred)[0, 1]
    out["within_mae"], out["within_n"] = (centred[0] - centred[1]).abs().mean(), int(many.sum())
    return out


def predictions(split):
    """(model, fold, seed) -> predictions on the test part"""
    P, S = {}, SPLIT[split]
    with ProcessPoolExecutor(5) as ex:
        for (_, f, s), p in ex.map(forest, [(split, f, s) for f in range(5) for s in (range(3) if split == "ecfp_split" else range(1))]):
            P["random forest", f, s] = p
    for f in range(5):
        tr, te = S[f"seed_{f}"]["train"], S[f"seed_{f}"]["test"]
        m = pd.Series(Y[tr]).groupby(SEQ[tr]).median()
        P["training median of the same sequence", f, 0] = np.array([m.get(q, np.median(Y[tr])) for q in SEQ[te]])
        if split == "ecfp_split":
            for tag in ("B0", "B1", "B1-noRet"):
                for s, folder in enumerate(("runs", "repeats/r1", "repeats/r2")):
                    P[tag, f, s] = np.load(RESULTS / folder / tag / f"{D}__{f}.npz")["test_score"]
    for file in sorted((RESULTS / "residue/final" / split).glob("*/*.npz")):
        f, s = map(int, file.stem.split("__"))
        z = np.load(file)
        assert (z["test_row"] == np.array(S[f"seed_{f}"]["test"])).all()
        P[file.parent.name, f, s // 100] = z["test_score"]
    return P


def table(split, ref="L"):
    P = predictions(split)
    for a, b in (("FDM", "B1-noRet"), ("FDM", "random forest"), ("L", "B1-noRet"), ("L", "L"), ("FDM", "FDM")):
        for f in range(5):
            for s in range(3):
                o = (s + 1) % 3 if a == b else s
                if (a, f, s) in P and (b, f, o) in P:
                    P[f"{a} + {b}", f, s] = (P[a, f, s] + P[b, f, o]) / 2
    t = pd.DataFrame([{"split": split, "model": m, "fold": f, "seed": s, **scores(split, f, p)} for (m, f, s), p in P.items()])
    g = t.groupby(["model", "fold"], sort=False)[["mae", "r2", "spearman", "within_r", "within_mae", "within_n"]].mean()
    o = g.groupby("model", sort=False).agg(runs=("mae", "size"), mae=("mae", "mean"), sd=("mae", lambda v: v.std(ddof=0)), r2=("r2", "mean"), spearman=("spearman", "mean"), within_r=("within_r", "mean"), within_mae=("within_mae", "mean"))
    o["runs"] = t.groupby("model").size()
    w = g["mae"].unstack(0)
    if ref in w:
        d = w.sub(w[ref], axis=0)
        o[f"minus {ref}"] = [f"{d[m].mean():+.3f}±{d[m].std(ddof=0):.3f} ({int((d[m] < 0).sum())}/5)" for m in o.index]
    print(f"\n{split}: test molecules per split {len(SPLIT[split]['seed_0']['test'])}, of them sharing a sequence with another test molecule {g['within_n'].mean():.0f}")
    print(o.round(3).sort_values("mae").to_string())
    return t


if __name__ == "__main__":
    for f in range(5):
        s = SPLIT["random_split"][f"seed_{f}"]
        if f == 0:
            print("random_split: test molecules whose sequence is also in training", round(np.isin(SEQ[s["test"]], SEQ[s["train"]]).mean(), 2))
    pd.concat([table(s) for s in SPLIT]).to_csv(RESULTS / "residue_summary.csv", index=False)
