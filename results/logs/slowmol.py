import sys, time; sys.path.insert(0, "/workspace/planb/code")
import numpy as np, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from data.variants import random_smiles
RDLogger.DisableLog("rdApp.*")
f = pq.ParquetFile("/workspace/planb/data/clm2_pretrain/small_molecules.parquet"); rng = np.random.default_rng(1); t = {"parse": 0, "canon": 0, "random": 0}; worst = []
t00 = time.time(); n = 0
for g in rng.choice(f.num_row_groups, 12, replace=False):
    for s in f.read_row_group(int(g))["smiles"].take(np.sort(rng.choice(5000, 400, replace=False))).to_pylist():
        a = time.time(); m = Chem.MolFromSmiles(s); b = time.time(); Chem.MolToSmiles(m); c = time.time(); random_smiles(m, rng); d = time.time()
        t["parse"] += b - a; t["canon"] += c - b; t["random"] += d - c; worst.append((d - a, s)); n += 1
    if time.time() - t00 > 30: break
print(n, {k: round(v / n * 1000, 3) for k, v in t.items()}, "ms per molecule"); print([(round(a * 1000), s[:150]) for a, s in sorted(worst, reverse=True)[:4]])
