"""Read only the SMILES column of the PeptideCLM-2 pretraining files over HTTP (about 5.5 GB instead of 34 GB).

fetch_columns.py <lipids|small_molecules|peptides>  ->  data/clm2_pretrain/<name>.parquet
"""
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA

name = sys.argv[1]
src = f"datasets/aaronfeller/peptideclm-2-pretraining-data/train/{name}.parquet"
out = DATA / "clm2_pretrain"
out.mkdir(parents=True, exist_ok=True)
fs = HfFileSystem()
meta = pq.ParquetFile(fs.open(src)).metadata
groups = meta.num_row_groups


local = threading.local()


def read(g):
    for attempt in range(8):
        try:
            if not hasattr(local, "f"):  # one open file per thread: every open costs requests to the Hub, which limits them
                local.f = pq.ParquetFile(fs.open(src, block_size=2 ** 20, cache_type="none"), metadata=meta)
            return local.f.read_row_group(g, columns=["smiles"])
        except Exception as e:  # dropped connection or "too many requests": wait, open again
            err = e
            local.__dict__.pop("f", None)
            time.sleep(20 * (attempt + 1))
    raise err


t0, rows = time.time(), 0
tmp = out / f".{name}.part"
with pq.ParquetWriter(tmp, pa.schema([("smiles", pa.string())]), compression="zstd") as w, ThreadPoolExecutor(6) as ex:
    for start in range(0, groups, 48):  # bounded number of row groups in memory
        for t in ex.map(read, range(start, min(start + 48, groups))):
            w.write_table(t.cast(pa.schema([("smiles", pa.string())])))
            rows += t.num_rows
        print(f"{name}: {min(start + 48, groups)}/{groups} groups, {rows:,} rows, {time.time()-t0:.0f}s", flush=True)
assert rows == meta.num_rows, (rows, meta.num_rows)
tmp.rename(out / f"{name}.parquet")
print("finished", name, rows, flush=True)
