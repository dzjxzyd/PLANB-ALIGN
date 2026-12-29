import sys, time; sys.path.insert(0, "/workspace/planb/code")
import torch, numpy as np
from model import pepbert
from data.variants import mutants
torch.backends.cuda.matmul.allow_tf32 = True
seq = np.load("/workspace/planb/data/pairs/seq.npy", mmap_mode="r")
c = torch.from_numpy(mutants(np.array(seq[:256]), 4, np.random.default_rng(0)).reshape(1024, 50)).cuda()
m = pepbert.load_pepbert().cuda().eval()
f = torch.compile(lambda x: pepbert.pooled(m, pepbert.ids_from_codes(x)))
g = lambda x: pepbert.pooled(m, pepbert.ids_from_codes(x))
with torch.no_grad():
    a, b = g(c), f(c); torch.backends.cuda.matmul.allow_tf32 = False; ref = g(c); torch.backends.cuda.matmul.allow_tf32 = True
    print("compiled vs plain", (a - b).abs().max().item(), "tf32 vs fp32", (a - ref).abs().max().item(), "float16 step at 1.0:", 2**-10)
    for name, h in (("plain", g), ("compiled", f)):
        for _ in range(3): h(c)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(20): h(c)
        torch.cuda.synchronize(); print(name, round((time.time() - t) / 20 * 1000, 1), "ms")
