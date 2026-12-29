import glob, numpy as np, pyarrow.parquet as pq, pyarrow.compute as pc
f = pq.ParquetFile(glob.glob("/workspace/planb/data/uniparc/*.parquet")[0]); print(f.metadata.num_rows, f.schema_arrow.names)
h = np.zeros(60, np.int64); std = 0
for g in range(f.num_row_groups):
    c = f.read_row_group(g, columns=["Sequence"]).column(0); n = pc.utf8_length(c).to_numpy(); h += np.bincount(n, minlength=60)[:60]
print("lengths", {i: int(x) for i, x in enumerate(h) if x}); print("shorter than 11:", int(h[:11].sum()), "of", int(h.sum()), "share %.3f" % (h[:11].sum() / h.sum()))
