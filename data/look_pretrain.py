"""What is in PeptideCLM-2's pretraining data? Uses its small mixed test file (205k rows) and the two downloaded parts."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.smiles_tokenizer import load_tokenizer
from paths import DATA

RDLogger.DisableLog("rdApp.*")
tok = load_tokenizer()
amide = Chem.MolFromSmarts("[NX3][CX4][CX3](=O)[NX3][CX4][CX3](=O)")


def describe(name, s):
    n = np.array([len(e.ids) for e in tok.encode_batch(s)])
    m = [Chem.MolFromSmiles(x) for x in s[:3000]]
    ok = [x for x in m if x is not None]
    print(f"{name:34s} rows {len(s):7d}  tokens mean {n.mean():.0f} median {np.median(n):.0f} 99% {np.percentile(n, 99):.0f} max {n.max()} | of 3000: readable {len(ok)/len(m):.3f}, "
          f"already canonical {np.mean([x is not None and Chem.MolToSmiles(x) == y for x, y in zip(m, s)]):.3f}, two peptide bonds in a row {np.mean([x.HasSubstructMatch(amide) for x in ok]):.3f}")
    print("     ", [x[:110] for x in s[:2]])


t = pd.read_parquet(hf_hub_download("aaronfeller/peptideclm-2-pretraining-data", "test/mixed.parquet", repo_type="dataset"), columns=["smiles", "source"])
print(t["source"].value_counts().to_dict())
for k, g in t.groupby("source"):
    describe("test file: " + str(k), g["smiles"].sample(min(5000, len(g)), random_state=0).tolist())
for f in ("small_molecules", "lipids"):
    x = pq.read_table(DATA / f"clm2_pretrain/{f}.parquet")["smiles"]
    pick = np.random.default_rng(0).choice(len(x), 5000, replace=False)
    describe(f"train/{f}", x.take(np.sort(pick)).to_pylist())
