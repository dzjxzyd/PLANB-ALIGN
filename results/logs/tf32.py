import sys; sys.path.insert(0,"/workspace/planb/code")
import numpy as np, torch, pandas as pd
from model import pepbert
from paths import BENCH
m = pepbert.load_pepbert().cuda().eval()
x = pd.read_csv(BENCH/"antiviral/fasta.csv")["feature"].astype(str).tolist()[:2000]
with torch.no_grad():
    torch.backends.cuda.matmul.allow_tf32 = False; a = pepbert.embed(m, x).float().cpu()
    torch.backends.cuda.matmul.allow_tf32 = True; b = pepbert.embed(m, x).float().cpu()
print("relative difference of h_a, TF32 against FP32: mean", float(((a-b).norm(dim=1)/a.norm(dim=1)).mean()), "max", float(((a-b).norm(dim=1)/a.norm(dim=1)).max()))
print("float16 storage alone:", float(((a-a.half().float()).norm(dim=1)/a.norm(dim=1)).mean()))
