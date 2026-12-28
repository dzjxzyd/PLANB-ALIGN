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


L = ["# Checks before the evaluation\n",
     "The first round ran with TF32, because the NVIDIA container switches it on (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1) and I had not noticed. The rules ask for FP32, "
     "so everything was repeated with TF32 off; the rows called \"FP32\" are the valid ones.\n",
     "## 1 and 3. PepBenchmark's own runners against the paper\n", "| data set | arithmetic | paper | here, mean ± sd | five splits | inside mean ± sd |", "|---|---|---|---|---|---|"]
rows = [(d, a, five(f, f"esm__{d}__{{}}.json")) for d in list(PAPER)[:3] for a, f in (("FP32", "official_fp32"), ("TF32", "official"))] + [("nc-cpp_pampa", "CPU", five("official", "rf__nc-cpp_pampa__{}.json"))]
for d, a, v in rows:
    m, s = PAPER[d]
    L.append(f"| {d} ({'random forest' if d.startswith('nc') else 'ESM2-8M'}) | {a} | {m}±{s} | {v.mean():.3f}±{v.std():.3f} | {', '.join(f'{x:.3f}' for x in v)} | {'yes' if abs(v.mean() - m) <= s else 'NO'} |")
L += ["\n## 2. Own code against the official runner, ESM2-8M, split by split\n", "| data set | arithmetic, GPU kernels | difference per split (own - official) | largest | limit | within |", "|---|---|---|---|---|---|"]
for d in list(PAPER)[:3]:
    lim = 0.01 if is_regression(d) else 0.5
    for name, a, b in (("FP32, deterministic", "own_fp32", "official_fp32"), ("TF32, deterministic", "own_det", "official_det"), ("TF32, default", "own", "official")):
        x = five(f"{a}/ESM2-8M", f"{d}__{{}}.json") - five(b, f"esm__{d}__{{}}.json")
        L.append(f"| {d} | {name} | {', '.join(f'{v:+.4f}' for v in x)} | {abs(x).max():.4f} | {lim} | {'yes' if abs(x).max() <= lim else 'NO'} |")
r = [json.loads((C / f / "esm__antimicrobial_E_coli_mic__1.json").read_text())["test"]["mae"] for f in ("official_det", "rep_official_a", "rep_official_b")]
o = [json.loads((C / f / "ESM2-8M/antimicrobial_E_coli_mic__1.json").read_text())["test"]["mae"] for f in ("own_det", "rep_own_a", "rep_own_b")]
L.append(f"\nThe same run repeated in deterministic mode, with TF32 (antimicrobial_E_coli_mic, split 1): official {r}, own {o}. Same number to the last digit = same computation; "
         "now and then a run still leaves the common path, with either code.")
r = [json.loads((C / f / "esm__antimicrobial_E_coli_mic__4.json").read_text())["test"]["mae"] for f in ("official_fp32", "rep_official_fp32_a", "rep_official_fp32_b")]
o = [json.loads((C / f / "ESM2-8M/antimicrobial_E_coli_mic__4.json").read_text())["test"]["mae"] for f in ("own_fp32", "rep_own_fp32_a", "rep_own_fp32_b")]
L.append(f"\nThe one split outside the limit in FP32 (antimicrobial_E_coli_mic, split 4), three runs each: official {[round(v, 4) for v in r]}, own {[round(v, 4) for v in o]}. "
         f"The official runner differs from itself by up to {max(r) - min(r):.4f} there, more than the two codes differ.")
if (C / "prec_fp32/B0/hemolytic__4.json").exists() and (C / "prec_bf16/B0/hemolytic__4.json").exists():
    a, b = five("prec_bf16/B0", "hemolytic__{}.json"), five("prec_fp32/B0", "hemolytic__{}.json")
    c = five("prec_fp32_true/B0", "hemolytic__{}.json")
    L += ["\n## bf16 against FP32, B0 on hemolytic\n", f"FP32 {c.mean():.2f}±{c.std():.2f} ({', '.join(f'{x:.2f}' for x in c)}), deterministic kernels; bf16 minus FP32 {(a - c).mean():+.2f}±{(a - c).std():.2f}: "
          f"{'inside' if abs((a - c).mean()) <= c.std() else 'OUTSIDE'} the seed spread of FP32.\n", f"First round: TF32 {b.mean():.2f}±{b.std():.2f} ({', '.join(f'{x:.2f}' for x in b)}); bf16 {a.mean():.2f}±{a.std():.2f} ({', '.join(f'{x:.2f}' for x in a)}). "
          f"Paired difference {(a - b).mean():+.2f}±{(a - b).std():.2f}: {'inside' if abs((a - b).mean()) <= b.std() else 'OUTSIDE'} the seed spread."]
diff = {}
for f in sorted((C / "p_fp32/P").glob("*.json")):
    x, y = (json.loads(q.read_text())["test"] for q in (f, C / "p_tf32/P" / f.name))
    k = "mae" if "mae" in x else "roc-auc"
    diff.setdefault(k, []).append(abs(x[k] - y[k]) * (1 if k == "mae" else 100))
L.append(f"\n## Row P: FP32 against the first round with TF32\n\nLargest difference of a single run: {max(diff['roc-auc']):.3f} AUC ({len(diff['roc-auc'])} runs), {max(diff['mae']):.4f} MAE ({len(diff['mae'])} runs).")
(C / "summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
