"""Row B-X: can the vectors of the two encoders replace each other? Frozen vectors, linear probe on the CPU (plan, section 9).

A probe is fitted on the training part of one encoder's vectors, its regularisation is chosen on the validation part of the same encoder,
and it is tested on both encoders. Classification: logistic regression; regression: ridge.
  probe.py B1 [--datasets natural] [--jobs 10]     -> results/probe/<model>/<data set>__<fold>.json
"""
import argparse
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

from paths import BENCH, DATA, NATURAL, Q10, RESULTS, RUNS, code_commit, is_regression, split_type

C_GRID, ALPHA_GRID = [0.1, 1, 10, 100, 1000], [0.001, 0.01, 0.1, 1, 10]


def vectors(tag, datasets):
    """z_a (letters) and z_s (canonical SMILES) of every molecule -> data/probe/<tag>/<data set>.npz"""
    import torch
    from diag.diagnostics import encode, load_run
    from eval.bench_models import canonical
    from model import pepbert
    from model.smiles_tokenizer import load_tokenizer, tokenize
    out = DATA / "probe" / tag
    out.mkdir(parents=True, exist_ok=True)
    enc, heads = load_run(RUNS / tag / "final")
    enc.eval()
    seq, tok = pepbert.load_pepbert().cuda().eval(), load_tokenizer()
    for d in datasets:
        if (out / f"{d}.npz").exists():
            continue
        letters, smiles = (pd.read_csv(BENCH / d / f"{c}.csv")["feature"].astype(str).tolist() for c in ("fasta", "smiles"))
        with torch.no_grad():
            z_a = heads.z_a(pepbert.embed(seq, letters).cuda()).cpu().numpy()
            h_s = encode(enc, tokenize(tok, [canonical(s) for s in smiles]))
            z_s = heads.z_s(h_s).cpu().numpy()
        np.savez(out / f"{d}.npz", a=z_a, s=z_s, h_s=h_s.float().cpu().numpy())
    del enc, heads, seq
    torch.cuda.empty_cache()


def one(job):
    tag, d, fold = job
    path = RESULTS / "probe" / tag / f"{d}__{fold}.json"
    if path.exists():
        return
    z = np.load(DATA / "probe" / tag / f"{d}.npz")
    y = pd.read_csv(BENCH / d / "label.csv")["feature"].to_numpy()
    s = {k: np.array(v) for k, v in json.loads((BENCH / d / f"{split_type(d)}.json").read_text())[f"seed_{fold}"].items()}
    reg, res = is_regression(d), {}
    for fit in "as":
        best = None
        for g in ALPHA_GRID if reg else C_GRID:
            m = (Ridge(alpha=g) if reg else LogisticRegression(C=g, max_iter=3000)).fit(z[fit][s["train"]], y[s["train"]])
            v = mean_squared_error(y[s["valid"]], m.predict(z[fit][s["valid"]])) if reg else log_loss(y[s["valid"]], m.predict_proba(z[fit][s["valid"]])[:, 1])
            if best is None or v < best[0]:
                best = (v, g, m)
        for test in "as":
            x = z[test][s["test"]]
            res[f"{fit}_to_{test}"] = float(mean_absolute_error(y[s["test"]], best[2].predict(x)) if reg else 100 * roc_auc_score(y[s["test"]], best[2].predict_proba(x)[:, 1]))
        res[f"strength_{fit}"] = best[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model_tag": tag, "dataset": d, "fold_seed": fold, "metric": "mae" if reg else "roc-auc", **res,
                                "n": [len(s[k]) for k in ("train", "valid", "test")], "code_commit": code_commit()}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--datasets", default="natural", choices=["natural", "q10"])
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    names = [d for d in (NATURAL if a.datasets == "natural" else Q10) if d in NATURAL]
    for t in a.tags:
        vectors(t, names)
        size = {d: len(np.load(DATA / "probe" / t / f"{d}.npz")["a"]) for d in names}
        with ProcessPoolExecutor(a.jobs) as ex:
            list(ex.map(one, [(t, d, f) for d in sorted(names, key=size.get, reverse=True) for f in range(5)]))
        print("finished", t, flush=True)
