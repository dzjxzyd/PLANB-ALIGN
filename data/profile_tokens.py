"""How the published PeptideCLM-2 tokenizer cuts the benchmark and the paired data: lengths, [UNK], over-long inputs."""
import collections
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.smiles_tokenizer import load_tokenizer
from paths import BENCH, NATURAL, NONCANON, PAIRS_RAW

tok = load_tokenizer()


def report(name, smiles, residues=None):
    enc = tok.encode_batch(smiles)
    n = np.array([len(e.ids) for e in enc])
    unk = collections.Counter(s[a:b] for s, e in zip(smiles, enc) for i, (a, b) in zip(e.ids, e.offsets) if i == 1)
    rows = np.mean([1 in e.ids for e in enc])
    per = f"tokens per residue {np.mean(n - 2) / np.mean(residues):.2f}" if residues is not None else ""
    print(f"{name:30s} n={len(n):6d} tokens mean {n.mean():.0f} median {np.median(n):.0f} max {n.max()}  >768: {(n > 768).sum()}  >2048: {(n > 2048).sum()}  "
          f"rows with [UNK] {rows:.4f}  {unk.most_common(6)} {per}")


t = pd.read_parquet(PAIRS_RAW, columns=["Reference sequence", "smiles"]).sample(20000, random_state=0)
report("UniRef50 pairs (20k sample)", t["smiles"].tolist(), t["Reference sequence"].str.len())
for d in NATURAL + NONCANON:
    f = pd.read_csv(BENCH / d / "fasta.csv")["feature"].astype(str)
    report(d, pd.read_csv(BENCH / d / "smiles.csv")["feature"].tolist(), f.str.len() if d in NATURAL else None)
