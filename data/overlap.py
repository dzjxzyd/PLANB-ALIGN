"""How much of the benchmark has been seen before? (evaluation rules, section 9)

  overlap.py noncanonical   molecules of the 5 non-canonical sets inside PeptideCLM-2's pretraining data and HELM-BERT's files (canonical SMILES)
  overlap.py natural        test sequences of the 26 natural sets inside the alignment pairs (UniRef50) and PepBERT's pretraining data (UniParc)
Writes results/overlap_<which>.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.dedup import benchmark_molecules, canonical
from paths import BENCH, DATA, NATURAL, NONCANON, RESULTS, THIRD, split_type

RESULTS.mkdir(exist_ok=True)


def in_parquet(path, column, wanted):
    """which of the wanted strings occur in this column"""
    f, found, values = pq.ParquetFile(path), set(), pa.array(sorted(wanted), pa.string())
    for g in range(f.num_row_groups):
        c = f.read_row_group(g, columns=[column]).column(0).cast(pa.string())
        found |= set(c.filter(pc.is_in(c, value_set=values)).to_pylist())
    return found


if sys.argv[1] == "noncanonical":
    bench = benchmark_molecules()
    wanted = {x for v in bench.values() for x in v}
    seen = {"PubChem part of the PeptideCLM-2 data": in_parquet(DATA / "clm2_pretrain/peptides.parquet", "smiles", wanted),
            "ESM Atlas part of the PeptideCLM-2 data": in_parquet(DATA / "clm2_pretrain/small_molecules.parquet", "smiles", wanted)}
    for f in ("chembl", "cremp", "propedia", "cycpeptmpdb"):  # not used for training, for information only
        s = pd.read_csv(THIRD / f"HELM-BERT/data/mlm/{f}_deduplicated.csv", usecols=["normalized_smiles"], low_memory=False)["normalized_smiles"].dropna()
        seen["HELM-BERT " + f] = wanted & {canonical(x) for x in s}
    rows = []
    for d, mol in bench.items():
        y = pd.read_csv(BENCH / d / "label.csv")["feature"].to_numpy()
        for k, v in seen.items():
            hit = np.array([m in v for m in mol])
            rows.append({"dataset": d, "source": k, "molecules": len(mol), "seen": int(hit.sum()), "share": round(hit.mean(), 4)}
                        | ({} if d == "nc-cpp_pampa" else {"share_of_positives": round(hit[y == 1].mean(), 4), "share_of_negatives": round(hit[y == 0].mean(), 4)}))
else:
    seqs = {d: pd.read_csv(BENCH / d / "fasta.csv")["feature"].astype(str).tolist() for d in NATURAL}
    wanted = {x for v in seqs.values() for x in v}
    uni = next((DATA / "uniparc").glob("*.parquet"))
    seen = {"UniRef50 pairs": in_parquet(next((DATA / "pairs_raw").glob("*.parquet")), "Reference sequence", wanted), "UniParc up to 50": in_parquet(uni, "Sequence", wanted)}
    rows = []
    for d, s in seqs.items():
        split = json.loads((BENCH / d / f"{split_type(d)}.json").read_text())
        for k, v in seen.items():
            hit = np.array([x in v for x in s])
            rows.append({"dataset": d, "source": k, "test_share_mean_of_5": round(float(np.mean([hit[split[f"seed_{i}"]["test"]].mean() for i in range(5)])), 4), "all_share": round(hit.mean(), 4)})
t = pd.DataFrame(rows)
t.to_csv(RESULTS / f"overlap_{sys.argv[1]}.csv", index=False)
print(t.to_string())
