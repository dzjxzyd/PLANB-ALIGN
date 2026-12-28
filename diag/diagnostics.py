"""Diagnostics E1 to E4 of the plan (section 8). Forward passes only; every call adds one row to results/diag.csv.

  python -m diag.diagnostics B0 [run/step_n ...]     the same on saved checkpoints; B0 = the published encoder (only E4 applies to it)
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import clm2
from model.align import Heads
from paths import CLM2, DATA, RESULTS, RUNS, code_commit
from train.batches import Flat

COLUMNS = ("run step e1_s2a_top1 e1_s2a_top10 e1_a2s_top1 e1_a2s_top10 e2_similar e2_similar_peptides e2_random e2_random_peptides e2_chance "
           "e2_similar_one_to_one e2_random_one_to_one e3_cos_self e3_cos_d e3_cos_nme e3_cos_other e3_self_above_d e3_self_above_nme "
           "e4_loss e4_accuracy e4_tokens seconds code_commit time").split()


def pack(seqs):
    """list of token id lists -> tensors for CLM2.packed"""
    n = np.array([len(x) for x in seqs])
    return (torch.from_numpy(np.concatenate([np.asarray(x, np.int64) for x in seqs])).cuda(), torch.from_numpy(np.concatenate([np.arange(k) for k in n])).cuda(),
            torch.from_numpy(np.r_[0, np.cumsum(n)].astype(np.int32)).cuda(), int(n.max()))


@torch.no_grad()
def encode(enc, seqs, tokens=150000, masks=None):
    """Pooled vectors h_s (N, 512) in input order; with masks (positions per sequence) also the logits at those positions."""
    order = np.argsort([len(x) for x in seqs], kind="stable")
    out, logits, i = torch.empty(len(seqs), 512, device="cuda"), [], 0
    while i < len(order):
        j, total = i, 0
        while j < len(order) and total + len(seqs[order[j]]) <= tokens:
            total += len(seqs[order[j]])
            j += 1
        part = order[i:j]
        ids, pos, cu, longest = pack([seqs[k] for k in part])
        with torch.autocast("cuda", torch.bfloat16):
            h = enc.packed(ids, pos, cu, longest)
            out[torch.from_numpy(part).cuda()] = clm2.CLM2.packed_mean(h, cu)
            if masks is not None:
                at = np.concatenate([int(cu[r]) + np.asarray(masks[k], np.int64) for r, k in enumerate(part)])
                logits.append((part, enc.sequence_head(h[torch.from_numpy(at).cuda()]).float()))
        i = j
    return (out, logits) if masks is not None else out


class Diagnostics:
    def __init__(self):
        d = DATA / "diag"
        self.held = np.load(d / "held.npy")
        tok = Flat(DATA / "pairs", "tok")
        self.smiles = [np.array(tok[i], np.int64) for i in self.held]  # canonical spelling
        self.h_a = torch.from_numpy(np.load(DATA / "pairs/ha.npy", mmap_mode="r")[np.sort(self.held)][np.argsort(np.argsort(self.held))]).cuda()
        self.mut = {k: (torch.from_numpy(np.load(d / f"mut_{k}_h.npy")), torch.from_numpy(np.load(d / f"mut_{k}_n.npy")).cuda()) for k in ("similar", "random")}
        self.e3, self.e4 = json.loads((d / "e3.json").read_text()), json.loads((d / "e4.json").read_text())

    @torch.no_grad()
    def measure(self, enc, heads):
        r = {}
        if heads is not None:
            z_s, z_a = heads.z_s(encode(enc, self.smiles)), heads.z_a(self.h_a)
            hits = {k: [] for k in ("e1_s2a_top1", "e1_s2a_top10", "e1_a2s_top1", "e1_a2s_top10")}
            for g in torch.arange(len(z_s), device="cuda").split(1000):
                sim = z_s[g] @ z_a[g].T
                for way, m in (("s2a", sim), ("a2s", sim.T)):
                    rank = (m > m.diagonal()[:, None]).sum(1)  # number of wrong candidates that score higher
                    hits[f"e1_{way}_top1"].append((rank < 1).float().mean())
                    hits[f"e1_{way}_top10"].append((rank < 10).float().mean())
            r |= {k: float(torch.stack(v).mean()) for k, v in hits.items()}
            own = (z_s * z_a).sum(1)
            for k, (h, n) in self.mut.items():
                s = torch.cat([torch.einsum("bd,bkd->bk", z_s[i], heads.z_a(h[i.cpu()].cuda())) for i in torch.arange(len(z_s), device="cuda").split(1000)])
                full = n == s.shape[1]  # exactly 20 different mutants, so that chance is 1/21
                r[f"e2_{k}"], r[f"e2_{k}_peptides"] = float((own[full] > s[full].max(1).values).float().mean()), int(full.sum())
                r[f"e2_{k}_one_to_one"] = float((own[full, None] > s[full]).float().mean())
            r["e2_chance"] = 1 / 21
            m = len(self.e3["d"])
            own_a, base = z_a[:m], own[:m]
            d, nme = ((heads.z_s(encode(enc, self.e3[k])) * own_a).sum(1) for k in ("d", "nme"))
            other = (z_s[torch.tensor(self.e3["other"], device="cuda")] * own_a).sum(1)
            r |= {"e3_cos_self": float(base.mean()), "e3_cos_d": float(d.mean()), "e3_cos_nme": float(nme.mean()), "e3_cos_other": float(other.mean()),
                  "e3_self_above_d": float((base > d).float().mean()), "e3_self_above_nme": float((base > nme).float().mean())}
        masked = []
        for x, at in zip(self.e4["ids"], self.e4["at"]):
            x = np.array(x)
            x[at] = clm2.MASK
            masked.append(x)
        _, parts = encode(enc, masked, masks=self.e4["at"])
        logits = torch.cat([p[1] for p in parts])
        truth = torch.tensor([self.e4["ids"][k][a] for part, _ in parts for k in part for a in self.e4["at"][k]], device="cuda")
        return r | {"e4_loss": float(F.cross_entropy(logits, truth)), "e4_accuracy": float((logits.argmax(1) == truth).float().mean()), "e4_tokens": len(truth)}

    def record(self, enc, heads, run, step):
        t0, was = time.time(), enc.training
        enc.eval()
        r = self.measure(enc, heads)
        enc.train(was)
        r = {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()}
        r |= {"run": run, "step": step, "seconds": round(time.time() - t0, 1), "code_commit": code_commit(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        path = RESULTS / "diag.csv"
        path.parent.mkdir(exist_ok=True)
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, COLUMNS)
            if new:
                w.writeheader()
            w.writerow(r)
        print("diagnostics", r, flush=True)
        return r


def load_run(folder):
    enc = clm2.load_clm2(folder / "encoder").cuda()
    heads = Heads().cuda()
    heads.load_state_dict(torch.load(folder / "heads.pt", map_location="cuda", weights_only=True)["heads"])
    return enc, heads.eval()


if __name__ == "__main__":
    d = Diagnostics()
    for tag in sys.argv[1:]:
        if tag == "B0":
            d.record(clm2.load_clm2(CLM2).cuda(), None, "B0", 0)
        else:
            d.record(*load_run(RUNS / tag), *tag.split("/"))
