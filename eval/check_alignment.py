"""Verdict on the three alignment checks (evaluation rules, section 4) and on bf16 against FP32 (section 10) -> results/checks/summary.md"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RESULTS, is_regression

C = RESULTS / "checks"
PAPER = {"nonfouling": (77.3, 1.3), "antiviral": (86.0, 1.1), "antimicrobial_E_coli_mic": (0.539, 0.023), "nc-cpp_pampa": (0.649, 0.006)}


def five(folder, pattern):
    v = []
    for k in range(5):
        r = json.loads((C / folder / pattern.format(k)).read_text())["test"]
        v.append(100 * r["roc-auc"] if "roc-auc" in r else r["mae"])
    return np.array(v)


L = ["# Checks before the evaluation\n", "## 1 and 3. PepBenchmark's own runners against the paper\n", "| data set | paper | here, mean ± sd | five splits | inside mean ± sd |", "|---|---|---|---|---|"]
rows = [(d, five("official", f"esm__{d}__{{}}.json")) for d in list(PAPER)[:3]] + [("nc-cpp_pampa", five("official", "rf__nc-cpp_pampa__{}.json"))]
for d, v in rows:
    m, s = PAPER[d]
    L.append(f"| {d} ({'random forest' if d.startswith('nc') else 'ESM2-8M'}) | {m}±{s} | {v.mean():.3f}±{v.std():.3f} | {', '.join(f'{x:.3f}' for x in v)} | {'yes' if abs(v.mean() - m) <= s else 'NO'} |")
L += ["\n## 2. Own code against the official runner, ESM2-8M, split by split\n", "| data set | GPU kernels | difference per split (own - official) | largest | limit | within |", "|---|---|---|---|---|---|"]
for d in list(PAPER)[:3]:
    lim = 0.01 if is_regression(d) else 0.5
    for name, a, b in (("default", "own", "official"), ("deterministic", "own_det", "official_det")):
        x = five(f"{a}/ESM2-8M", f"{d}__{{}}.json") - five(b, f"esm__{d}__{{}}.json")
        L.append(f"| {d} | {name} | {', '.join(f'{v:+.4f}' for v in x)} | {abs(x).max():.4f} | {lim} | {'yes' if abs(x).max() <= lim else 'NO'} |")
r = [json.loads((C / f / "esm__antimicrobial_E_coli_mic__1.json").read_text())["test"]["mae"] for f in ("official_det", "rep_official_a", "rep_official_b")]
o = [json.loads((C / f / "ESM2-8M/antimicrobial_E_coli_mic__1.json").read_text())["test"]["mae"] for f in ("own_det", "rep_own_a", "rep_own_b")]
L.append(f"\nThe same run repeated in deterministic mode (antimicrobial_E_coli_mic, split 1): official {r}, own {o}. Same number to the last digit = same computation; "
         "now and then a run still leaves the common path, with either code.")
if (C / "prec_fp32/B0/hemolytic__4.json").exists() and (C / "prec_bf16/B0/hemolytic__4.json").exists():
    a, b = five("prec_bf16/B0", "hemolytic__{}.json"), five("prec_fp32/B0", "hemolytic__{}.json")
    L += ["\n## bf16 against FP32, B0 on hemolytic\n", f"FP32 {b.mean():.2f}±{b.std():.2f} ({', '.join(f'{x:.2f}' for x in b)}); bf16 {a.mean():.2f}±{a.std():.2f} ({', '.join(f'{x:.2f}' for x in a)}). "
          f"Paired difference {(a - b).mean():+.2f}±{(a - b).std():.2f}: {'inside' if abs((a - b).mean()) <= b.std() else 'OUTSIDE'} the seed spread of FP32."]
(C / "summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
