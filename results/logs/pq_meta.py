import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
fs = HfFileSystem()
for f in ["train/lipids", "train/peptides", "train/small_molecules", "test/mixed"]:
    p = f"datasets/aaronfeller/peptideclm-2-pretraining-data/{f}.parquet"
    m = pq.ParquetFile(fs.open(p)).metadata
    cols = {m.schema.column(i).name: i for i in range(m.num_columns)}
    size = lambda n: round(sum(m.row_group(g).column(cols[n]).total_compressed_size for g in range(m.num_row_groups)) / 1e9, 3)
    print(f, "rows", m.num_rows, "groups", m.num_row_groups, "rows in group 0", m.row_group(0).num_rows, "GB:", {n: size(n) for n in ["smiles", "source", "split", "ExactMolWt", "HeavyAtomCount"]}, flush=True)
