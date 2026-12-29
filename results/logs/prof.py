"""where does a training step spend its time? (synthetic loop on real batches)"""
import json, sys, time, os
sys.path.insert(0, "/workspace/planb/code")
import torch, torch.nn.functional as F
from model import clm2, pepbert
from paths import *
from train.batches import Steps
torch.backends.cuda.matmul.allow_tf32 = True
cfg = json.load(open("/workspace/planb/code/configs/B1-noRet.json"))
ds = Steps(cfg, 1000); batches = [ds[i] for i in range(3)]
print("tokens per batch", [len(b["ids"]) for b in batches])
seq = pepbert.load_pepbert().cuda().eval()
def bench(name, f, n=12):
    for i in range(4): f(i)
    torch.cuda.synchronize(); t = time.time()
    for i in range(n): f(i)
    torch.cuda.synchronize(); print(f"{name:50s} {(time.time()-t)/n*1000:.0f} ms", flush=True)
def mut(i):
    b = batches[i % 3]["mutants"].cuda(); B, K, W = b.shape
    with torch.no_grad(): return pepbert.pooled(seq, pepbert.ids_from_codes(b.view(B * K, W)))
bench("mutant vectors, FP32", mut)
for mode in ("eager", "pieces", "whole"):
    enc = clm2.load_clm2(CLM2).cuda().train()
    if mode == "pieces":
        for b in enc.transformer.blocks: b.before = torch.compile(b.before, dynamic=True); b.after = torch.compile(b.after, dynamic=True)
    if mode == "whole":
        for b in enc.transformer.blocks: b.packed = torch.compile(b.packed, dynamic=True)
    def step(i):
        b = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batches[i % 3].items()}
        with torch.autocast("cuda", torch.bfloat16):
            h = enc.packed(b["ids"], b["pos"], b["cu"], b["longest"]); p = clm2.CLM2.packed_mean(h, b["cu"])
        (p ** 2).mean().backward()
        for q in enc.parameters(): q.grad = None
    torch.cuda.reset_peak_memory_stats()
    try: bench("encoder forward + backward, " + mode, step); print("   peak GB", round(torch.cuda.max_memory_allocated() / 2**30, 1))
    except Exception as e: print(mode, "failed:", str(e)[:300])
