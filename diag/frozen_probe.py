"""What do the pooled vectors contain before any fine-tuning? (extra analysis for G1, not in the plan)

Linear probe on the frozen vector that fine-tuning starts from: h_s of the SMILES encoder (B0, B1, B1-noRet), h_a of PepBERT (P, natural sets only).
Q10 data sets, the benchmark's own splits; inputs standardised on the training part, regularisation chosen on the validation part.
  python -m diag.frozen_probe P B0 B1 B1-noRet      -> results/frozen_probe.csv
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
from sklearn.metrics import log_loss, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.preprocessing import StandardScaler

from paths import BENCH, CLM2, DATA, NONCANON, Q10, RESULTS, RUNS, is_regression, split_type

OUT = DATA / "frozen"


def vectors(tag):
    import torch
    from diag.diagnostics import encode, load_run
    from eval.bench_models import canonical
    from model import clm2, pepbert
    from model.smiles_tokenizer import load_tokenizer, tokenize
    assert not torch.backends.cuda.matmul.allow_tf32
    enc = pepbert.load_pepbert() if tag == "P" else clm2.load_clm2(CLM2) if tag == "B0" else load_run(RUNS / tag / "final")[0]
    enc = enc.cuda().eval()
    tok = load_tokenizer()
    for d in Q10:
        if (tag == "P" and d in NONCANON) or (OUT / f"{tag}__{d}.npy").exists():
            continue
        x = pd.read_csv(BENCH / d / ("fasta.csv" if tag == "P" else "smiles.csv"))["feature"].astype(str).tolist()
        with torch.no_grad():
            h = pepbert.embed(enc, x) if tag == "P" else encode(enc, tokenize(tok, [canonical(s) for s in x]))
        np.save(OUT / f"{tag}__{d}.npy", h.float().cpu().numpy())


def one(job):
    tag, d, fold = job
    x, y = np.load(OUT / f"{tag}__{d}.npy"), pd.read_csv(BENCH / d / "label.csv")["feature"].to_numpy()
    s = {k: np.array(v) for k, v in json.loads((BENCH / d / f"{split_type(d)}.json").read_text())[f"seed_{fold}"].items()}
    x, reg, best = StandardScaler().fit(x[s["train"]]).transform(x), is_regression(d), None
    for g in ([10, 100, 1000, 10000, 100000] if reg else [1e-4, 1e-3, 1e-2, 1e-1, 1]):
        m = (Ridge(alpha=g) if reg else LogisticRegression(C=g, max_iter=3000)).fit(x[s["train"]], y[s["train"]])
        v = mean_squared_error(y[s["valid"]], m.predict(x[s["valid"]])) if reg else log_loss(y[s["valid"]], m.predict_proba(x[s["valid"]])[:, 1])
        if best is None or v < best[0]:
            best = (v, g, m)
    t = s["test"]
    return {"model": tag, "dataset": d, "fold": fold, "strength": best[1],
            "value": mean_absolute_error(y[t], best[2].predict(x[t])) if reg else 100 * roc_auc_score(y[t], best[2].predict_proba(x[t])[:, 1])}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tags = sys.argv[1:]
    for t in tags:
        vectors(t)
    with ProcessPoolExecutor(3) as ex:
        r = pd.DataFrame(ex.map(one, [(t, d, f) for d in Q10 for t in tags for f in range(5) if (OUT / f"{t}__{d}.npy").exists()]))
    r.to_csv(RESULTS / "frozen_probe.csv", index=False)
    g = r.groupby(["dataset", "model"])["value"].agg(["mean", lambda v: v.std(ddof=0)]).reset_index()
    g["text"] = [f"{a:.3f}±{b:.3f}" if is_regression(d) else f"{a:.1f}±{b:.1f}" for d, a, b in zip(g["dataset"], g["mean"], g.iloc[:, 3])]
    print(g.pivot(index="dataset", columns="model", values="text").reindex(index=Q10, columns=tags).to_string())
    print(r["strength"].value_counts().to_dict())
