import os, sys
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path[:0] = ["/workspace/planb/code", "/workspace/planb/code/eval", "/workspace/planb/third_party/PepBenchmark/src"]
import numpy as np, torch
torch.use_deterministic_algorithms(True)
from paths import *
import bench_models as M, run_bench as R
from pepbenchmark.model import plm_model as O
from pepbenchmark.utils.seed import set_seed
d, fold = "antimicrobial_E_coli_mic", 1
cfg = O.PLMConfig(model_name=str(HF / "esm2_t6_8M_UR50D"), task_type="regression")
task = O.build_task_adapter("regression")
set_seed(43); off = O.ModelFactory.build_model(cfg, task).cuda().train(); tok = O.ModelFactory.build_tokenizer(cfg)
set_seed(43); own, tokenize, pad = M.build("ESM2-8M", True); own = own.cuda().train()
po, pw = dict(off.named_parameters()), dict(own.named_parameters())
pw = {k.replace("encoder.esm.", "esm."): v for k, v in pw.items()}
print("same names", set(po) == set(pw), "same order", list(po) == list(pw), "same start weights", all(torch.equal(po[k], pw[k]) for k in po))
x, y, split = R.load(d, "fasta", fold)
idx = split["train"][:64]
a = O.TrainerFactory.build_collator(tok)([{**{k: v[i] for k, v in tok([x[j] for j in idx], truncation=True, max_length=60).items()}, "labels": float(y[idx[i]])} for i in range(64)])
b = R.Collate(pad)([{"input_ids": i, "labels": float(y[j])} for i, j in zip(tokenize([x[j] for j in idx]), idx)])
print("same batch", {k: (torch.equal(a[k], b[k]), a[k].dtype, b[k].dtype) for k in a})
oa, ob = off(**{k: v.cuda() for k, v in a.items()}), own(**{k: v.cuda() for k, v in b.items()})
print("loss", oa["loss"].item(), ob["loss"].item(), "same logits", torch.equal(oa["logits"], ob["logits"]), oa["loss"].dtype, ob["loss"].dtype)
oa["loss"].backward(); ob["loss"].backward()
diff = {k: (po[k].grad - pw[k].grad).abs().max().item() for k in po if po[k].grad is not None}
print("largest gradient difference", max(diff.values()), [k for k, v in diff.items() if v > 0][:5], "grad None differs", [k for k in po if (po[k].grad is None) != (pw[k].grad is None)])
aa, bb = O.TrainerFactory.build_training_arguments(cfg, "/dev/shm/x1", 43), O.TrainerFactory.build_training_arguments(cfg, "/dev/shm/x2", 43)
from transformers import Trainer
ta, tb = Trainer(model=off, args=aa), Trainer(model=own, args=bb)
for t in (ta, tb):
    t.create_optimizer(); print("groups", [(len(g["params"]), g["weight_decay"]) for g in t.optimizer.param_groups], type(t.optimizer).__name__, t.optimizer.defaults.get("fused"), t.optimizer.defaults.get("foreach"))
na, nb = [{id(p): n for n, p in m.named_parameters()} for m in (off, own)]
oa, ob = [na[id(p)] for g in ta.optimizer.param_groups for p in g["params"]], [nb[id(p)].replace("encoder.esm.", "esm.") for g in tb.optimizer.param_groups for p in g["params"]]
print("same optimizer order", oa == ob)
