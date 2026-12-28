"""The numbers that decision point G1 asks for (plan, section 10), from results/: printed as Markdown for the report."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.collect import compare, long_table, main_metric
from paths import NATURAL, Q10_NAT_CLS, Q10_NAT_REG, Q10_NC, RESULTS, is_regression

ESM = {"nonfouling": 77.3, "antiviral": 86.0, "antiparasitic": 90.7, "hemolytic": 84.5, "toxicity": 69.6, "antimicrobial_E_coli_mic": 0.539, "hemolytic_hc50": 0.422}
RF = {"nonfouling": 76.4, "antiviral": 84.2, "antiparasitic": 86.8, "hemolytic": 82.7, "toxicity": 64.3, "antimicrobial_E_coli_mic": 0.593, "hemolytic_hc50": 0.517,
      "nc-antibacterial": 94.4, "nc-hemolytic": 96.1, "nc-cpp_pampa": 0.649}
t = long_table()
m = main_metric(t[t["protocol"] != "probe"]).pivot_table(index=["dataset", "fold_seed"], columns="model_tag", values="value")
f = lambda d, v: "" if pd.isna(v) else f"{v:.3f}" if is_regression(d) else f"{v:.1f}"
g = lambda d, v: "" if v.isna().any() or len(v) < 5 else f"{f(d, v.mean())}±{f(d, v.std(ddof=0))}"
models = [c for c in ("rule", "P", "B0", "B1-noRet", "B1", "B1-noHard") if c in m]
print("| data set | RF, paper | ESM2-8M, paper | " + " | ".join(models) + " | B1 - B0 | B1 - B1-noRet |\n|" + "---|" * (5 + len(models)))
for d in Q10_NAT_CLS + ["mean"] + Q10_NAT_REG + Q10_NC:
    if d == "mean":
        x = m.loc[Q10_NAT_CLS].groupby("fold_seed").mean()
        print(f"| mean of these 5 | {np.mean([RF[k] for k in Q10_NAT_CLS]):.1f} | {np.mean([ESM[k] for k in Q10_NAT_CLS]):.1f} | " + " | ".join(g("toxicity", x[c]) for c in models)
              + " | " + " | ".join(f"{(x['B1'] - x[o]).mean():+.2f}±{(x['B1'] - x[o]).std(ddof=0):.2f}" for o in ("B0", "B1-noRet") if o in m) + " |")
        continue
    x = m.loc[d]
    p = "+.3f" if is_regression(d) else "+.2f"
    diff = [format((x["B1"] - x[o]).mean(), p) + "±" + format((x["B1"] - x[o]).std(ddof=0), p[1:]) for o in ("B0", "B1-noRet") if o in m]
    print(f"| {d} | {f(d, RF[d])} | {f(d, ESM.get(d, np.nan))} | " + " | ".join(g(d, x[c]) for c in models) + " | " + " | ".join(diff) + " |")
print("\n**Diagnostics at the end of training**\n")
dg = pd.read_csv(RESULTS / "diag.csv")
last = dg.sort_values("step").groupby("run").tail(1).set_index("run")
print(last[[c for c in last.columns if c.startswith("e")]].T.round(3).to_markdown())
print("\n**Probes (B-X)**\n")
pr = t[t["protocol"] == "probe"]
for tag, x in pr.groupby("model_tag"):
    w = x.pivot_table(index=["dataset", "fold_seed"], columns="input_mode", values="value")
    cols = ["probe_aa_to_aa", "probe_aa_to_smiles", "probe_smiles_to_smiles", "probe_smiles_to_aa"]
    for name, sets in (("Q10, 5 classification", Q10_NAT_CLS), ("22 classification", [d for d in NATURAL if not is_regression(d)]), ("4 regression", [d for d in NATURAL if is_regression(d)])):
        have = [d for d in sets if d in w.index.get_level_values(0)]
        if len(have) == len(sets):
            v = w.loc[have].groupby("dataset").mean().mean()
            print(f"{tag}, {name}: " + ", ".join(f"{c[6:]} {v[c]:.3f}" if "regression" in name else f"{c[6:]} {v[c]:.1f}" for c in cols))
mp = RESULTS / "modification_probe.csv"
if mp.exists():
    print("\n**Modified peptides, extra diagnostics**\n\n" + pd.read_csv(mp).to_markdown(index=False))
