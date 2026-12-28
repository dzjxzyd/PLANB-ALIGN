"""Gather all runs into results/pepbench_long.csv (evaluation rules, section 10) and print summary tables.

  collect.py                      rebuild the long table from results/runs and results/probe
  collect.py --compare B1 B0      paired difference on the same seeds, per data set and per group

Values: ROC-AUC times 100 ("roc-auc") and MAE ("mae"), plus pr-auc, mcc, rmse and spearman for information. Standard deviations use ddof=0.
Rows with input_mode "rule" are the reference rule "any modification means positive"; probe rows carry protocol "probe".
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import (BENCH, BENCH_COMMIT, NAT_CLS, NAT_REG, NC_CLS, NC_REG, Q10, Q10_NAT_CLS, Q10_NAT_REG, Q10_NC, RESULTS, code_commit, is_regression, split_type)

COLUMNS = ("plan model_tag checkpoint input_mode dataset task split_type run_seed fold_seed metric value n_train n_valid n_test best_epoch max_len_tokens "
           "truncated_frac protocol precision code_commit pepbench_commit date").split()
GROUPS = {"22 natural classification": NAT_CLS, "4 natural regression": NAT_REG, "4 non-canonical classification": NC_CLS, "nc-cpp_pampa": NC_REG,
          "Q10: 5 natural classification": Q10_NAT_CLS, "Q10: 2 natural regression": Q10_NAT_REG, "Q10: 2 non-canonical classification": Q10_NC[:2]}
KEEP = {"roc-auc": 100, "pr-auc": 100, "mcc": 1, "mae": 1, "rmse": 1, "spearman": 1}
PROBE = {"a_to_a": "probe_aa_to_aa", "s_to_s": "probe_smiles_to_smiles", "a_to_s": "probe_aa_to_smiles", "s_to_a": "probe_smiles_to_aa"}


def modified(helm):
    """False only for one linear chain of the 20 natural residues with free ends"""
    chains, links = helm.split("$")[0].split("|"), helm.split("$")[1]
    names = [x for c in chains for x in re.sub(r"^\w+\{|\}$", "", c).split(".")]
    return not (len(chains) == 1 and links == "" and set(names) <= set("ACDEFGHIKLMNPQRSTVWY"))


def long_table():
    rows = []
    for f in sorted((RESULTS / "runs").glob("*/*.json")):
        r = json.loads(f.read_text())
        for m, scale in KEEP.items():
            if m in r["test"]:
                rows.append({"plan": "B", **{k: r[k] for k in COLUMNS if k in r}, "metric": m, "value": r["test"][m] * scale, "n_train": r["n"][0], "n_valid": r["n"][1], "n_test": r["n"][2]})
    for f in sorted((RESULTS / "probe").glob("*/*.json")):
        r = json.loads(f.read_text())
        for k, mode in PROBE.items():
            rows.append({"plan": "B", "model_tag": "B-X" if r["model_tag"] == "B1" else "B-X:" + r["model_tag"], "checkpoint": f"runs/{r['model_tag']}/final", "input_mode": mode,
                         "dataset": r["dataset"], "task": "regression" if r["metric"] == "mae" else "binary_classification", "split_type": split_type(r["dataset"]),
                         "run_seed": 42 + r["fold_seed"], "fold_seed": r["fold_seed"], "metric": r["metric"], "value": r[k], "n_train": r["n"][0], "n_valid": r["n"][1], "n_test": r["n"][2],
                         "truncated_frac": 0.0, "protocol": "probe", "precision": "fp32", "code_commit": r["code_commit"], "pepbench_commit": BENCH_COMMIT})
    for d in NC_CLS:
        flag, y = pd.read_csv(BENCH / d / "helm.csv")["feature"].map(modified).to_numpy(), pd.read_csv(BENCH / d / "label.csv")["feature"].to_numpy()
        s = json.loads((BENCH / d / f"{split_type(d)}.json").read_text())
        for k in range(5):
            t = s[f"seed_{k}"]
            rows.append({"plan": "B", "model_tag": "rule", "checkpoint": "none", "input_mode": "rule", "dataset": d, "task": "binary_classification", "split_type": split_type(d), "run_seed": 42 + k,
                         "fold_seed": k, "metric": "roc-auc", "value": 100 * roc_auc_score(y[t["test"]], flag[t["test"]]), "n_train": len(t["train"]), "n_valid": len(t["valid"]), "n_test": len(t["test"]),
                         "truncated_frac": 0.0, "protocol": "exact", "precision": "fp32", "code_commit": code_commit(), "pepbench_commit": BENCH_COMMIT})
    t = pd.DataFrame(rows, columns=COLUMNS)
    t.to_csv(RESULTS / "pepbench_long.csv", index=False)
    return t


def main_metric(t):
    return t[t["metric"] == np.where(t["dataset"].map(is_regression), "mae", "roc-auc")]


def summary(t):
    """data set x model, mean ± sd over the five splits, and group averages where a group is complete"""
    t = main_metric(t).copy()
    t["model"] = np.where(t["protocol"] == "probe", t["model_tag"] + " " + t["input_mode"].str.replace("probe_", ""), t["model_tag"])
    g = t.groupby(["dataset", "model"])["value"].agg(["mean", lambda v: v.std(ddof=0), "size"]).reset_index()
    g.columns = ["dataset", "model", "mean", "sd", "n"]
    text = lambda r: (f"{r['mean']:.3f}±{r['sd']:.3f}" if is_regression(r["dataset"]) else f"{r['mean']:.1f}±{r['sd']:.1f}") + ("" if r["n"] == 5 else f" (n={r['n']})")
    g["text"] = g.apply(text, axis=1)
    order = [d for d in Q10 + NAT_CLS + NAT_REG + NC_CLS + NC_REG if d in set(g["dataset"])]
    order = list(dict.fromkeys(order))
    table = g.pivot(index="dataset", columns="model", values="text").reindex(order).fillna("")
    full = g[g["n"] == 5].pivot(index="dataset", columns="model", values="mean")
    for name, members in GROUPS.items():
        if len(members) > 1 and set(members) <= set(full.index):
            m = full.loc[members]
            table.loc["mean, " + name] = [("" if m[c].isna().any() else f"{m[c].mean():.3f}" if "regression" in name else f"{m[c].mean():.1f}") for c in table.columns]
    return table


def compare(t, a, b):
    """a minus b on the same (run_seed, fold_seed); per group the difference of the group average on each seed"""
    w = main_metric(t[t["protocol"] != "probe"]).pivot_table(index=["dataset", "fold_seed"], columns="model_tag", values="value")
    diff = (w[a] - w[b]).dropna().unstack("fold_seed")
    diff = diff[diff.notna().all(axis=1)]
    rows = [{"what": d, "difference": diff.loc[d].mean(), "sd over seeds": diff.loc[d].std(ddof=0), "seeds better": int(((diff.loc[d] < 0) if is_regression(d) else (diff.loc[d] > 0)).sum())} for d in diff.index]
    for name, members in GROUPS.items():
        if len(members) > 1 and set(members) <= set(diff.index):
            v, per, reg = diff.loc[members].mean(), diff.loc[members].mean(axis=1), "regression" in name
            better, limit = int(((per < 0) if reg else (per > 0)).sum()), 0.01 if reg else 0.5
            same = max(better, len(members) - better) > len(members) / 2 and (np.sign(v.mean()) == np.sign(per.median()))
            rows.append({"what": "mean, " + name, "difference": v.mean(), "sd over seeds": v.std(ddof=0), "sets better": f"{better}/{len(members)}",
                         "verdict": "different" if abs(v.mean()) > limit and same else "no difference that can be told"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", nargs=2, action="append", default=[])
    a = ap.parse_args()
    t = long_table()
    s = summary(t)
    s.to_csv(RESULTS / "summary.csv")
    print(s.to_string())
    for x, y in a.compare:
        c = compare(t, x, y)
        c.to_csv(RESULTS / f"compare_{x}_vs_{y}.csv", index=False)
        print(f"\n{x} minus {y}\n" + c.round(3).to_string())
