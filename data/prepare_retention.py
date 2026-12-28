"""The retention pool: molecules on which the SMILES encoder keeps doing masked prediction while it is being aligned (plan, section 4).

200,000 rows drawn uniformly at random from PeptideCLM-2's own pretraining data (117.7 million rows, three files). Note that two file
names of that data set are swapped: "peptides" holds the PubChem small molecules (108 million), "small_molecules" the natural peptides
of the ESM Atlas (9.5 million). Molecules of the five non-canonical benchmark sets are removed (canonical SMILES); 2,000 are held out.
data/retention/: smi.npy + smi_off.npy (text), source.npy (index into SOURCES), train.npy, val.npy, info.json
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.dedup import benchmark_molecules, canonical
from data.variants import random_smiles
from model.smiles_tokenizer import load_tokenizer
from paths import DATA

N, HELD, SEED, MAX_TOKENS = 200000, 2000, 0, 2048
SOURCES = {"peptides": "PubChem small molecules", "small_molecules": "ESM Atlas natural peptides", "lipids": "LMSD lipids"}  # file name -> real content


def check(s):
    """-> canonical SMILES; None if RDKit cannot read it; "changed" if a random spelling is a different molecule"""
    c = canonical(s)
    if c is None:
        return None
    return c if canonical(random_smiles(Chem.MolFromSmiles(s), np.random.default_rng(len(s)))) == c else "changed"


def take(name, rows):
    """the given rows (sorted) of one file, reading only the row groups that are needed"""
    f, out, start = pq.ParquetFile(DATA / f"clm2_pretrain/{name}.parquet"), [], 0
    for g in range(f.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        a, b = np.searchsorted(rows, [start, start + n])
        if b > a:
            out += f.read_row_group(g).column(0).take(pa.array(rows[a:b] - start)).to_pylist()
        start += n
    return out


if __name__ == "__main__":
    sizes = {k: pq.ParquetFile(DATA / f"clm2_pretrain/{k}.parquet").metadata.num_rows for k in SOURCES}
    rng = np.random.default_rng(SEED)
    pick = rng.choice(sum(sizes.values()), int(N * 1.05), replace=False)  # 5 % spare, for the ones that drop out
    src, text, start = np.zeros(len(pick), np.int8), np.empty(len(pick), object), 0
    for j, (k, n) in enumerate(sizes.items()):
        at = np.flatnonzero((pick >= start) & (pick < start + n))
        at = at[np.argsort(pick[at])]
        text[at], src[at] = take(k, pick[at] - start), j
        start += n
    print("drawn", {v: int((src == j).sum()) for j, v in enumerate(SOURCES.values())}, flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p:
        canon = p.map(check, text, chunksize=500)
    bench = benchmark_molecules()
    forbidden = {x for v in bench.values() for x in v}
    n_tok = np.array([len(e.ids) for e in load_tokenizer().encode_batch(list(text))])
    fate, seen, good = {}, set(), []
    for i, c in enumerate(canon):
        why = ("unreadable" if c is None else "a random spelling changes the molecule" if c == "changed" else "benchmark molecule" if c in forbidden
               else "too long" if n_tok[i] > MAX_TOKENS else "duplicate" if c in seen else "kept")
        fate[why] = fate.get(why, 0) + 1
        if why == "kept":
            seen.add(c)
            good.append(i)
            if len(good) == N:
                break
    good = np.array(good)
    out = DATA / "retention"
    out.mkdir(exist_ok=True)
    raw = [canon[i].encode() for i in good]
    np.save(out / "smi.npy", np.frombuffer(b"".join(raw), np.uint8))
    np.save(out / "smi_off.npy", np.r_[0, np.cumsum([len(x) for x in raw])])
    np.save(out / "source.npy", src[good])
    order = rng.permutation(len(good))
    np.save(out / "val.npy", np.sort(order[:HELD]))
    np.save(out / "train.npy", np.sort(order[HELD:]))
    info = {"available": {v: sizes[k] for k, v in SOURCES.items()}, "looked_at": sum(fate.values()), "fate": fate,
            "kept": {v: int((src[good] == j).sum()) for j, v in enumerate(SOURCES.values())}, "held_out": HELD, "seed": SEED,
            "tokens": {v: round(float(n_tok[good][src[good] == j].mean()), 1) for j, v in enumerate(SOURCES.values())}, "tokens_mean": float(n_tok[good].mean()),
            "tokens_max": int(n_tok[good].max())}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
