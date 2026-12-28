"""Paired data for the alignment, as flat arrays that the data workers can map into memory.

data/pairs/  seq.npy (N, 50) letter codes, 0 = padding | len.npy | tok.npy + tok_off.npy canonical SMILES as token ids, [CLS] and [SEP] included
             smi.npy + smi_off.npy canonical SMILES as text | train.npy, held.npy row numbers (20,000 held out, fixed seed) | info.json
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.smiles_tokenizer import load_tokenizer
from paths import DATA, PAIRS_RAW

HELD, SEED, WIDTH = 20000, 0, 50
OK = set("ACDEFGHIKLMNPQRSTVWY")


def group(g):
    t = pq.ParquetFile(PAIRS_RAW).read_row_group(g, columns=["Reference sequence", "smiles"])
    seqs, smiles = t["Reference sequence"].to_pylist(), t["smiles"].to_pylist()
    good = [i for i, s in enumerate(seqs) if set(s) <= OK and len(s) <= WIDTH]
    seqs, smiles, dropped = [seqs[i] for i in good], [smiles[i] for i in good], len(seqs) - len(good)
    seq = np.zeros((len(seqs), WIDTH), np.uint8)
    for i, s in enumerate(seqs):
        seq[i, :len(s)] = np.frombuffer(s.encode(), np.uint8)
    ids = [np.array(e.ids, np.uint16) for e in load_tokenizer().encode_batch(smiles)]
    text = [np.frombuffer(s.encode(), np.uint8) for s in smiles]
    return seq, np.concatenate(ids), np.array([len(x) for x in ids]), np.concatenate(text), np.array([len(x) for x in text]), dropped


if __name__ == "__main__":
    t0 = time.time()
    out = DATA / "pairs"
    out.mkdir(exist_ok=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as p:
        parts = p.map(group, range(pq.ParquetFile(PAIRS_RAW).num_row_groups), chunksize=1)
    seq = np.concatenate([x[0] for x in parts])
    n = len(seq)
    assert len(np.unique(seq, axis=0)) == n  # no sequence twice, so no false negatives and nothing shared between train and held-out
    order = np.random.default_rng(SEED).permutation(n)
    np.save(out / "seq.npy", seq)
    np.save(out / "len.npy", (seq > 0).sum(1).astype(np.int16))
    np.save(out / "tok.npy", np.concatenate([x[1] for x in parts]))
    np.save(out / "tok_off.npy", np.r_[0, np.cumsum(np.concatenate([x[2] for x in parts]))])
    np.save(out / "smi.npy", np.concatenate([x[3] for x in parts]))
    np.save(out / "smi_off.npy", np.r_[0, np.cumsum(np.concatenate([x[4] for x in parts]))])
    np.save(out / "held.npy", np.sort(order[:HELD]))
    np.save(out / "train.npy", np.sort(order[HELD:]))
    ntok = np.concatenate([x[2] for x in parts])
    info = {"rows": n, "dropped_nonstandard_or_long": sum(x[5] for x in parts), "held_out": HELD, "train": n - HELD, "seed": SEED,
            "tokens_mean": float(ntok.mean()), "tokens_max": int(ntok.max()), "tokens_total": int(ntok.sum()), "seconds": round(time.time() - t0)}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(info)
