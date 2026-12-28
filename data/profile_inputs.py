"""Sizes, lengths and letters of the paired data and of every benchmark data set (no model involved)."""
import collections
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import BENCH, NATURAL, NONCANON, PAIRS_RAW, is_regression

df = pd.read_parquet(PAIRS_RAW, columns=["Reference sequence", "Length"])
s = df["Reference sequence"]
n = s.str.len()
print("rows", len(s), "unique", s.nunique(), "| length column correct:", bool((n == df["Length"]).all()))
print("length: mean %.1f median %d min %d max %d" % (n.mean(), n.median(), n.min(), n.max()))
print("count per length", dict(enumerate(np.bincount(n).tolist())))
bad = s.map(lambda x: not set(x) <= set("ACDEFGHIKLMNPQRSTVWY"))
print("with letters outside the 20 standard ones:", int(bad.sum()), collections.Counter("".join(s[bad])).most_common(30) if bad.any() else "")
train = set(s)
for d in NATURAL + NONCANON:
    y = pd.read_csv(BENCH / d / "label.csv")["feature"]
    f = pd.read_csv(BENCH / d / "fasta.csv")["feature"].astype(str)
    m = pd.read_csv(BENCH / d / "smiles.csv")["feature"].astype(str)
    odd = int(f.map(lambda x: not set(x) <= set("ACDEFGHIKLMNPQRSTVWY")).sum())
    lab = "mean %.2f sd %.2f" % (y.mean(), y.std()) if is_regression(d) else "positives %.2f" % y.mean()
    print(f"{d:30s} n={len(y):6d} {lab:20s} residues median {f.str.len().median():.0f} max {f.str.len().max()}  "
          f"SMILES characters max {m.str.len().max()}  odd letters {odd}  sequence in UniRef50 pairs {f.isin(train).mean():.3f}")
