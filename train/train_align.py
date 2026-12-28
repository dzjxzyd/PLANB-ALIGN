"""Align the SMILES encoder (PeptideCLM-2) with the frozen sequence encoder (PepBERT-large).

  train_align.py --config configs/B1.json [--steps N] [--name other-folder]
Writes runs/<name>/: config.json, log.jsonl (every 200 steps), step_<n>/ (encoder in the published format + heads.pt), resume.pt, final/.
Start it again with the same arguments to continue after an interruption.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn.functional as F

from model import clm2, pepbert
from model.align import Heads, clip_loss
from paths import CLM2, DATA, RESULTS, RUNS, code_commit
from train.batches import loader


def lr_factor(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def save(folder, enc, heads, meta):
    clm2.save_clm2(enc, folder / "encoder", CLM2)
    torch.save({"heads": heads.state_dict(), **meta}, folder / "heads.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name")
    ap.add_argument("--steps", type=int, help="stop early (speed test)")
    ap.add_argument("--no-diag", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    name = a.name or cfg["name"]
    run = RUNS / name
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True

    n_train = len(np.load(DATA / "pairs/train.npy", mmap_mode="r"))
    total = cfg["epochs"] * (n_train // cfg["batch"])  # the schedule always covers the full run
    last = min(total, a.steps or total)
    enc = clm2.load_clm2(CLM2).cuda().train().compile()
    heads = Heads(tau=cfg["tau_init"], tau_min=cfg["tau_min"], tau_max=cfg["tau_max"]).cuda()
    seq_enc = pepbert.load_pepbert().cuda().eval().requires_grad_(False)
    embed_codes = torch.compile(lambda codes: pepbert.pooled(seq_enc, pepbert.ids_from_codes(codes)).half())
    h_a = torch.from_numpy(np.load(DATA / "pairs/ha.npy")).cuda()  # float16, 1.2 GB
    encoder_params = [p for n, p in enc.named_parameters() if cfg["ret_batch"] or not n.startswith("sequence_head")]
    head_params = [p for n, p in heads.named_parameters() if n != "log_tau"]
    opt = torch.optim.AdamW([{"params": encoder_params, "lr": cfg["lr_encoder"]}, {"params": head_params, "lr": cfg["lr_heads"]},
                             {"params": [heads.log_tau], "lr": cfg["lr_heads"], "weight_decay": 0.0}], weight_decay=cfg["weight_decay"], fused=True)
    base = [g["lr"] for g in opt.param_groups]
    everything = encoder_params + head_params + [heads.log_tau]
    start = 0
    if (run / "resume.pt").exists():
        r = torch.load(run / "resume.pt", map_location="cuda", weights_only=False)
        enc.load_state_dict(r["enc"])
        heads.load_state_dict(r["heads"])
        opt.load_state_dict(r["opt"])
        start = r["step"]
        torch.set_rng_state(r["cpu_rng"].cpu())
        torch.cuda.set_rng_state(r["gpu_rng"].cpu())
        print("continue from step", start, flush=True)
    info = {**cfg, "name": name, "total_steps": total, "train_pairs": n_train, "code_commit": code_commit(), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "start_step": start}
    (run / ("config.json" if start == 0 else f"config_resume_{start}.json")).write_text(json.dumps(info, indent=1))
    log = open(run / "log.jsonl", "a", buffering=1)
    diag = None
    if not a.no_diag:
        from diag.diagnostics import Diagnostics
        diag = Diagnostics()

    data, sums, count, tokens, waited, t0 = loader(cfg, last, start), {}, 0, 0, 0.0, time.time()
    for step in range(start, last):
        w = time.time()
        b = next(data)
        waited += time.time() - w
        b = {k: v.cuda(non_blocking=True) if torch.is_tensor(v) else v for k, v in b.items()}
        f = lr_factor(step, cfg["warmup"], total)
        for g, lr in zip(opt.param_groups, base):
            g["lr"] = lr * f
        with torch.no_grad():  # sequence side: computed in single precision and rounded to float16, like the stored vectors
            z_mut_in = None
            if cfg["mutants"]:
                B, K, W = b["mutants"].shape
                z_mut_in = embed_codes(b["mutants"].view(B * K, W))
        with torch.autocast("cuda", torch.bfloat16):
            h = enc.packed(b["ids"], b["pos"], b["cu"], b["longest"])
            B = cfg["batch"]
            cu = b["cu"][:B + 1]
            h_s = clm2.CLM2.packed_mean(h[:b["n_pair_tokens"]], cu)
            ret = F.cross_entropy(enc.sequence_head(h[b["mask_at"]]).float(), b["mask_true"]) if cfg["ret_batch"] else None
        with torch.autocast("cuda", enabled=False):
            z_a = heads.z_a(h_a[b["rows"]])
            z_mut = None if z_mut_in is None else heads.z_a(z_mut_in).view(B, K, -1)
            clip, parts = clip_loss(heads.z_s(h_s), z_a, z_mut, heads.log_tau)
        loss = clip if ret is None else clip + cfg["ret_weight"] * ret
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(everything, cfg["clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        heads.clamp()
        parts |= {"loss": loss.detach(), "loss_clip": clip.detach(), "grad_norm": norm}
        if ret is not None:
            parts["loss_ret"] = ret.detach()
        for k, v in parts.items():
            sums[k] = sums.get(k, 0) + v
        count += 1
        tokens += b["ids"].shape[0]
        done = step + 1
        if done % cfg["log_every"] == 0 or done == last:
            m = {k: float(v) / count for k, v in sums.items()}
            sec = time.time() - t0
            row = {"step": done, "epoch": round(done * cfg["batch"] / n_train, 3), **{k: round(v, 5) for k, v in m.items()}, "tau": round(float(heads.log_tau.exp()), 5),
                   "lr": base[0] * f, "steps_per_s": round(count / sec, 2), "tokens_per_s": round(tokens / sec), "waiting_for_data": round(waited / sec, 3),
                   "gpu_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), "time": time.strftime("%H:%M:%S")}
            log.write(json.dumps(row) + "\n")
            print(row, flush=True)
            assert math.isfinite(m["loss"]), "loss is not finite"
            sums, count, tokens, waited, t0 = {}, 0, 0, 0.0, time.time()
        if done % cfg["checkpoint_every"] == 0 and not a.steps:
            save(run / f"step_{done}", enc, heads, {"step": done})
            tmp = run / "resume.tmp"
            torch.save({"enc": enc.state_dict(), "heads": heads.state_dict(), "opt": opt.state_dict(), "step": done,
                        "cpu_rng": torch.get_rng_state(), "gpu_rng": torch.cuda.get_rng_state()}, tmp)
            tmp.rename(run / "resume.pt")
            if diag:
                diag.record(enc, heads, name, done)
            t0 = time.time()
    if not a.steps:
        save(run / "final", enc, heads, {"step": last})
        if diag and last % cfg["checkpoint_every"]:
            diag.record(enc, heads, name, last)
        (run / "finished").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print("finished", flush=True)


if __name__ == "__main__":
    main()
