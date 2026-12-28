"""Are the SMILES of the paired data right? Two questions per row, on a random sample:
  same     smiles == MolToSmiles(MolFromSequence(sequence))                      (the check in the plan)
  correct  smiles is the same molecule as one built from text templates of the 20 L residues, a route that does not use MolFromSequence
  random   a random spelling (read from SMILES, as in training) is still the same molecule
check_pairs.py [rows] [processes]
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import PAIRS_RAW
from data.variants import random_smiles

RESIDUE = dict(A="N[C@@H](C)C(=O)", C="N[C@@H](CS)C(=O)", D="N[C@@H](CC(=O)O)C(=O)", E="N[C@@H](CCC(=O)O)C(=O)", F="N[C@@H](Cc1ccccc1)C(=O)",
               G="NCC(=O)", H="N[C@@H](Cc1c[nH]cn1)C(=O)", I="N[C@@H]([C@@H](C)CC)C(=O)", K="N[C@@H](CCCCN)C(=O)", L="N[C@@H](CC(C)C)C(=O)",
               M="N[C@@H](CCSC)C(=O)", N="N[C@@H](CC(=O)N)C(=O)", P="N1[C@@H](CCC1)C(=O)", Q="N[C@@H](CCC(=O)N)C(=O)",
               R="N[C@@H](CCCNC(=N)N)C(=O)", S="N[C@@H](CO)C(=O)", T="N[C@@H]([C@H](O)C)C(=O)", V="N[C@@H](C(C)C)C(=O)",
               W="N[C@@H](Cc1c[nH]c2ccccc12)C(=O)", Y="N[C@@H](Cc1ccc(O)cc1)C(=O)")


def check(row):
    seq, smi, k = row
    built = Chem.MolToSmiles(Chem.MolFromSmiles("".join(RESIDUE[a] for a in seq) + "O"))
    m = Chem.MolFromSmiles(smi)
    again = Chem.MolToSmiles(m)
    rnd = Chem.MolToSmiles(Chem.MolFromSmiles(random_smiles(m, np.random.default_rng(k))))
    return (smi == Chem.MolToSmiles(Chem.MolFromSequence(seq)), again == built, smi == built, rnd == again,
            Chem.MolToSmiles(m, isomericSmiles=False) == Chem.MolToSmiles(Chem.MolFromSmiles(built), isomericSmiles=False))


if __name__ == "__main__":
    n, procs = int(sys.argv[1]) if len(sys.argv) > 1 else 10000, int(sys.argv[2]) if len(sys.argv) > 2 else 4
    t = pd.read_parquet(PAIRS_RAW, columns=["Reference sequence", "smiles"]).sample(n, random_state=1)
    rows = list(zip(t["Reference sequence"], t["smiles"], range(n)))
    with Pool(procs) as p:
        r = np.array(p.map(check, rows, chunksize=100))
    names = ["smiles == MolToSmiles(MolFromSequence)", "smiles is the correct molecule (template route)", "smiles is also the canonical string",
             "random spelling keeps the molecule", "correct apart from stereochemistry"]
    for a, b in zip(names, r.mean(0)):
        print(f"{a:50s} {b:.4%}")
    wrong = [rows[i] for i in np.flatnonzero(~r[:, 1])[:3]]
    for s, smi, _ in wrong:
        print("example of a wrong row:", s, smi)
    if (~r[:, 1]).any():
        L = np.array([len(x[0]) for x in rows])
        print("share of wrong rows by length:", {f"{a}-{a+9}": round(float((~r[(L >= a) & (L < a + 10), 1]).mean()), 3) for a in (11, 21, 31, 41)})
        has = lambda c: np.array([c in x[0] for x in rows])
        print("share of wrong rows with / without a residue:", {c: (round(float((~r[has(c), 1]).mean()), 3), round(float((~r[~has(c), 1]).mean()), 3)) for c in RESIDUE if has(c).any() and (~has(c)).any()})
