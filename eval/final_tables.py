"""Final tables (plan B, sections 11 and 12): the layout of the paper's tables 2, 3 and 4, and paired comparisons between our own rows.

  python -m eval.final_tables [results folder] [--plan-a <plan A's pepbench_long.csv>]
Needs only pepbench_long.csv (from collect.py) and eval/paper_baselines.csv, so it also runs away from the GPU machine. Writes into the results folder:
table2_natural_classification.csv, table3_natural_regression.csv, table4_noncanonical.csv, comparisons.csv, final_tables.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.collect import main_metric
from paths import NAT_CLS, NAT_REG, NATURAL, NC_CLS, NC_REG, NONCANON, RESULTS, is_regression

ap = argparse.ArgumentParser()
ap.add_argument("results", nargs="?", type=Path, default=RESULTS)
ap.add_argument("--plan-a", type=Path)
a = ap.parse_args()

t = main_metric(pd.read_csv(a.results / "pepbench_long.csv"))
paper = pd.read_csv(Path(__file__).with_name("paper_baselines.csv"))
runs = t[t["protocol"] != "probe"].pivot_table(index=["dataset", "fold_seed"], columns="model_tag", values="value")
text = lambda d, m, s: f"{m:.3f}±{s:.3f}" if is_regression(d) else f"{m:.1f}±{s:.1f}"
md = lambda x: "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [x.columns, ["---"] * x.shape[1], *x.itertuples(index=False)])  # without the package tabulate
short = lambda d, m: f"{m:.3f}" if is_regression(d) else f"{m:.1f}"
out = ["# 方案 B：PepBenchmark 全部结果\n",
       "均值±标准差（5 个划分，`ddof=0`）。带 * 的列是论文里的数字，其余是这次跑的。分类是 ROC-AUC×100，越高越好；回归是 MAE，越低越好。\n"]


def cell(d, model):
    if model.endswith("*"):
        r = paper[(paper["dataset"] == d) & (paper["model"] == model[:-1])]
        return (np.nan, "–") if r.empty else (r["mean"].iloc[0], text(d, r["mean"].iloc[0], r["std"].iloc[0]))
    if model not in runs or d not in runs.index.get_level_values(0):
        return np.nan, "–"
    v = runs.loc[d, model].dropna()
    return (np.nan, "–" if v.empty else f"（{len(v)}/5）") if len(v) < 5 else (v.mean(), text(d, v.mean(), v.std(ddof=0)))


def table(name, title, sets, models, average):
    rows, values = [], {}
    for d in sets:
        got = {m: cell(d, m) for m in models}
        values[d] = {m: g[0] for m, g in got.items()}
        rows.append({"数据集": f"`{d}`", **{m: g[1] for m, g in got.items()}})
    if average:
        v = pd.DataFrame(values).T.loc[average]
        rows.insert(len(average), {"数据集": f"**{len(average)} 个的平均**", **{m: "–" if v[m].isna().any() else f"**{short(average[0], v[m].mean())}**" for m in models}})
    x = pd.DataFrame(rows)
    x.to_csv(a.results / f"{name}.csv", index=False)
    out.append(f"## {title}\n\n{md(x)}\n")


OURS = ["P", "B0", "B1", "B1-noRet"]
table("table2_natural_classification", "天然肽，分类（对应论文表 2）", NAT_CLS, ["RF*", "ChemBERTa*", "PeptideCLM*", "ESM2-8M*", "ESM2-150M-F*"] + OURS, NAT_CLS)
table("table3_natural_regression", "天然肽，回归（对应论文表 3）", NAT_REG, ["RF*", "ChemBERTa*", "PeptideCLM*", "ESM2-8M*", "ESM2-150M-F*"] + OURS, NAT_REG)
table("table4_noncanonical", "非天然肽（对应论文表 4）", NONCANON, ["rule", "RF*", "XGBoost*", "ChemBERTa*", "PeptideCLM*"] + OURS[1:], NC_CLS)
out.append("`rule` 是“有任何修饰就判阳性”这条规则的 AUC。非天然部分以 `nc-cpp_pampa` 的 MAE 为主要指标。\n")

# paired differences: same split and seed, first per split, then mean and sd over the five splits
GROUPS = [("22 个天然分类", NAT_CLS), ("4 个天然回归", NAT_REG), ("4 个非天然分类", NC_CLS), ("nc-cpp_pampa", NC_REG)]
rows = []
for x, y in (("B1", "B0"), ("B1-noRet", "B0"), ("B1", "B1-noRet"), ("B1", "P"), ("B1-noRet", "P"), ("B0", "P")):
    for name, sets in GROUPS:
        if not {x, y} <= set(runs) or any(d not in runs.index.get_level_values(0) or runs.loc[d, [x, y]].isna().any(axis=None) for d in sets):
            continue
        d = (runs[x] - runs[y]).loc[sets].unstack("fold_seed")
        v, per, reg = d.mean(), d.mean(axis=1), is_regression(sets[0])
        good = (per < 0) if reg else (per > 0)
        better, same = int(good.sum()), max(good.sum(), len(sets) - good.sum()) > len(sets) / 2
        agree = np.sign(v.mean()) == (np.sign(per).mode().iloc[0])
        real = abs(v.mean()) > (0.01 if reg else 0.5) and same and agree
        rows.append({"比较": f"{x} 减 {y}", "分组": name, "配对差": f"{v.mean():+.3f}±{v.std(ddof=0):.3f}" if reg else f"{v.mean():+.2f}±{v.std(ddof=0):.2f}",
                     "变好的数据集": f"{better}/{len(sets)}", "变好的划分": f"{int(((v < 0) if reg else (v > 0)).sum())}/5",
                     "判断": ("变好" if (v.mean() < 0) == reg else "变差") if real else "没有可分辨的差别"})
c = pd.DataFrame(rows)
c.to_csv(a.results / "comparisons.csv", index=False)
out.append("## 配对比较\n\n同一个划分、同一个种子上先求差，再对 5 个划分取均值和标准差。判断按评测规范第 11 节：分组平均差超过 0.5 AUC 或 0.01 MAE，并且多数数据集同方向，才算有差别。\n\n" + md(c) + "\n")

# B-X: linear probes on frozen vectors
pr = t[t["protocol"] == "probe"]
MODES = {"aa_to_aa": "序列→序列", "aa_to_smiles": "序列→SMILES", "smiles_to_smiles": "SMILES→SMILES", "smiles_to_aa": "SMILES→序列"}
for tag in sorted(pr["model_tag"].unique()):
    q = pr[pr["model_tag"] == tag].copy()
    q["mode"] = q["input_mode"].str.replace("probe_", "")
    g = q.groupby(["dataset", "mode"])["value"].agg(["mean", lambda v: v.std(ddof=0), "size"])
    g.columns = ["mean", "sd", "n"]
    assert (g["n"] == 5).all() and q["dataset"].nunique() == 26
    r = [{"数据集": f"`{d}`", **{MODES[m]: text(d, *g.loc[(d, m), ["mean", "sd"]]) for m in MODES}} for d in NATURAL]
    for name, sets, at in (("4 个回归的平均", NAT_REG, 26), ("22 个分类的平均", NAT_CLS, 22)):
        r.insert(at, {"数据集": f"**{name}**", **{MODES[m]: "**" + short(sets[0], g["mean"].unstack("mode").loc[sets, m].mean()) + "**" for m in MODES}})
    x = pd.DataFrame(r)
    label = "B1" if tag == "B-X" else tag.split(":")[1]
    x.to_csv(a.results / f"table_bx_{label}.csv", index=False)
    out.append(f"## B-X：冻结向量加线性探针（{label}）\n\n箭头左边是训练探针用的输入，右边是测试时的输入。\n\n{md(x)}\n")

if a.plan_a:  # the row that both plans run (evaluation rules, section 5): same seeds, so the runs are compared one by one
    b = main_metric(pd.read_csv(a.plan_a))
    b = b[b["model_tag"].eq("PepBERT-large-UniParc") & b["input_mode"].eq("letters") & b["protocol"].eq("exact")]
    w = runs["P"].dropna().to_frame("B").join(b.set_index(["dataset", "fold_seed"])["value"].rename("A"), how="inner")
    w["gap"] = (w["A"] - w["B"]).abs()
    reg = w.index.get_level_values(0).map(is_regression)
    limit = np.where(reg, 0.01, 0.5)
    far = w[w["gap"] > limit]
    print(f"P row against plan A: {len(w)} runs, largest gap {w['gap'][~reg].max():.4f} AUC and {w['gap'][reg].max():.5f} MAE, outside the tolerance {len(far)}")
    print(far.round(4).to_string() if len(far) else "")
    out.append(f"## P 行和方案 A 的核对\n\n两边各自跑同样的种子，共 {len(w)} 次运行。最大差：分类 {w['gap'][~reg].max():.3f} AUC，回归 {w['gap'][reg].max():.4f} MAE；超出容差（0.5 AUC、0.01 MAE）的有 {len(far)} 次。\n")

(a.results / "final_tables.md").write_text("\n".join(out))
print("\n".join(out))
