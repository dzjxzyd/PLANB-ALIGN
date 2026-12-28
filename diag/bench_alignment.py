"""How good is the alignment on the benchmark's own peptides? (extra analysis for question Q3, CPU only, no labels in the first two parts)

  1 cosine between the two vectors of the same peptide and retrieval among 1,000 peptides, by length; all 26 natural sets together
  2 the lengths of the alignment data next to those of the benchmark
  3 the loss of the crossed probes, by data set, against the share of peptides shorter than 11 residues
  python -m diag.bench_alignment B1      -> results/bench_alignment_<model>.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import BENCH, DATA, NAT_CLS, NATURAL, RESULTS

tag = sys.argv[1]
seq, a, s = {}, [], []
for d in NATURAL:
    with np.load(DATA / "probe" / tag / f"{d}.npz") as f:
        z_a, z_s = f["a"], f["s"]
    for i, x in enumerate(pd.read_csv(BENCH / d / "fasta.csv")["feature"].astype(str)):
        if x not in seq:
            seq[x] = len(a)
            a.append(z_a[i])
            s.append(z_s[i])
a, s, n = np.stack(a), np.stack(s), np.array([len(x) for x in seq])
rng, rows = np.random.default_rng(0), []
bins = [(1, 4), (5, 7), (8, 10), (11, 15), (16, 20), (21, 30), (31, 40), (41, 50)]
for lo, hi in bins:
    at = np.flatnonzero((n >= lo) & (n <= hi))
    top = []
    for _ in range(10):
        g = rng.choice(at, min(1000, len(at)), replace=False)
        m = s[g] @ a[g].T
        top.append([(m.argmax(1) == np.arange(len(g))).mean(), (m.argmax(0) == np.arange(len(g))).mean()])
    t = np.mean(top, 0)
    rows.append({"residues": f"{lo}-{hi}", "peptides": len(at), "cosine_same_peptide": (a[at] * s[at]).sum(1).mean(), "top1_smiles_to_letters": t[0], "top1_letters_to_smiles": t[1]})
print(pd.DataFrame(rows).round(3).to_string(index=False))
pd.DataFrame(rows).to_csv(RESULTS / f"bench_alignment_{tag}.csv", index=False)
pairs = np.load(DATA / "pairs/len.npy")
print("\nshare shorter than 11 residues: alignment data %.3f, benchmark (natural, unique) %.3f" % ((pairs < 11).mean(), (n < 11).mean()))
print("median length: alignment data %d, benchmark %d" % (np.median(pairs), np.median(n)))
out = []
for d in NAT_CLS:
    r = [json.loads(f.read_text()) for f in (RESULTS / "probe" / tag).glob(f"{d}__*.json")]
    L = pd.read_csv(BENCH / d / "fasta.csv")["feature"].astype(str).str.len()
    f = lambda k: np.mean([x[k] for x in r])
    out.append({"dataset": d, "short": (L < 11).mean(), "median": L.median(), "letters_probe_loss": f("a_to_a") - f("a_to_s"), "smiles_probe_loss": f("s_to_s") - f("s_to_a")})
o = pd.DataFrame(out).sort_values("short")
print("\n" + o.round(2).to_string(index=False))
print("correlation of the loss with the share of short peptides: %.2f, %.2f" % (o["letters_probe_loss"].corr(o["short"]), o["smiles_probe_loss"].corr(o["short"])))
