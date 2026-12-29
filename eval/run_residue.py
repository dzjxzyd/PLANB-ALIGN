"""PepBERT that also sees the modification of each residue (experiment after plan B, nc-cpp_pampa).

Every residue is its natural-analogue letter, as in row P on fasta.csv, plus a vector of its real monomer (data/monomers.py) that one linear layer adds to the
letter's embedding. The layer starts at zero, so training starts exactly at PepBERT. Everything else is the benchmark's protocol; only the new layer has its own
learning rate (--new-lr), chosen on the validation loss.
variants: L letters only | F + flags | FD + flags, descriptors | FDM + flags, descriptors, Morgan counts
          FDM-shuffled  every molecule gets the residue vectors of another molecule with the same number of residues
          FDM-scratch, L-scratch  random weights instead of PepBERT's
          B0, B1, B1-noRet  the SMILES models, for splits that they have not been run on
  run_residue.py --variants L F --split ecfp_split --shifts 0 100 200 --out residue/lr1e-3
"""
import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import EarlyStoppingCallback, Trainer

import bench_models as M
import run_bench as R
from data.monomers import vectors
from model import pepbert
from paths import BENCH, RESULTS, code_commit

D = "nc-cpp_pampa"
BLOCKS = {"L": [], "F": ["flags"], "FD": ["flags", "desc"], "FDM": ["flags", "desc", "morgan"]}
SMILES = ("B0", "B1", "B1-noRet")


class ResidueBert(nn.Module):
    """letters + residue vectors -> mean over residues, like model/pepbert.pooled"""

    def __init__(self, pretrained):
        super().__init__()
        self.core, self.add = pepbert.load_pepbert(pretrained), None
        self.core.projection_layer = nn.Identity()

    def forward(self, ids, extra):
        x = self.core.src_embed(ids)
        if self.add is not None:
            x = x + self.add(extra)
        h = self.core.encoder(self.core.src_pos(x), (ids != pepbert.PAD)[:, None, None, :])
        m = ((ids != pepbert.PAD) & (ids != pepbert.SOS) & (ids != pepbert.EOS)).unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp(min=1)


class ResidueRegressor(nn.Module):
    def __init__(self, dim, pretrained):
        super().__init__()
        self.encoder = ResidueBert(pretrained)
        self.classifier = M.Head(pepbert.DIM, 1)  # made before the new layer, so that all variants start from the same head
        if dim:
            self.encoder.add = nn.Linear(dim, pepbert.DIM, bias=False)
            nn.init.zeros_(self.encoder.add.weight)

    def forward(self, input_ids, extra, labels=None):
        y = self.classifier(self.encoder(input_ids, extra))
        return ({} if labels is None else {"loss": nn.functional.mse_loss(y.squeeze(-1), labels.float())}) | {"logits": y}


class Rows(torch.utils.data.Dataset):
    def __init__(self, ids, extra, y):
        self.ids, self.extra, self.y = ids, extra, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "extra": self.extra[i], "labels": self.y[i]}


def collate(rows):
    n, dim = max(len(r["input_ids"]) for r in rows), rows[0]["extra"].shape[1]
    ids, extra = torch.full((len(rows), n), pepbert.PAD), torch.zeros(len(rows), n, dim)
    for i, r in enumerate(rows):
        k = len(r["input_ids"])
        ids[i, :k] = torch.tensor(r["input_ids"])
        extra[i, 1:k - 1] = torch.from_numpy(r["extra"])  # [SOS] and [EOS] stay zero
    return {"input_ids": ids, "extra": extra, "labels": torch.tensor([r["labels"] for r in rows])}


class TwoRates(Trainer):
    """the benchmark's optimiser, with another learning rate for the new layer"""
    new_lr = None

    def create_optimizer(self):
        super().create_optimizer()
        add = getattr(self.model.encoder, "add", None)
        if add is not None and self.new_lr != self.args.learning_rate:
            for g in self.optimizer.param_groups:
                g["params"] = [p for p in g["params"] if p is not add.weight]
            self.optimizer.add_param_group({"params": [add.weight], "lr": self.new_lr, "weight_decay": 0.0})
        return self.optimizer


def run(variant, split_name, fold, shift, new_lr, out, lr=5e-5):
    seed = 42 + fold + shift
    smiles = variant in SMILES
    x = pd.read_csv(BENCH / D / ("smiles.csv" if smiles else "fasta.csv"))["feature"].astype(str).tolist()
    y = [float(v) for v in pd.read_csv(BENCH / D / "label.csv")["feature"]]
    split = json.loads((BENCH / D / f"{split_name}.json").read_text())[f"seed_{fold}"]
    cfg = R.PLMConfig(model_name=variant, task_type="regression", runtime=R.RuntimeSettings(bf16=smiles), training=R.TrainingSettings(learning_rate=lr))
    task = R.build_task_adapter("regression")
    R.set_seed(seed)
    if smiles:
        model, tokenize, pad = M.build(variant, True)
        ids = R.tokens(variant, D, x, range(len(x)), tokenize)
        part = {k: R.Rows([ids[i] for i in split[k]], [y[i] for i in split[k]]) for k in ("train", "valid", "test")}
        col = R.Collate(pad)
    else:
        name, _, special = variant.partition("-")
        extra = vectors(pd.read_csv(BENCH / D / "helm.csv")["feature"].astype(str), BLOCKS[name]) if BLOCKS[name] else [np.zeros((len(s), 0), np.float32) for s in x]
        if special == "shuffled":
            rng, by = np.random.default_rng(seed), {}
            for i, e in enumerate(extra):
                by.setdefault(len(e), []).append(i)
            swapped = list(extra)
            for rows in by.values():
                for i, j in zip(rows, rng.permutation(rows)):
                    swapped[i] = extra[j]
            extra = swapped
        model = ResidueRegressor(extra[0].shape[1], special != "scratch")
        ids = pepbert.tokenize(x)
        part = {k: Rows([ids[i] for i in split[k]], [extra[i] for i in split[k]], [y[i] for i in split[k]]) for k in ("train", "valid", "test")}
        col = collate
    tmp = Path("/dev/shm/planb_eval") / f"res_{variant}_{split_name}_{fold}_{shift}_{os.getpid()}"
    try:
        args = R.TrainerFactory.build_training_arguments(cfg, str(tmp), seed)
        args.remove_unused_columns = False
        t = TwoRates(model=model, args=args, train_dataset=part["train"], eval_dataset=part["valid"], compute_metrics=task.prediction_to_metrics, data_collator=col,
                     callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.training.early_stopping_patience)])
        t.new_lr = new_lr
        R.quiet(t)
        t0 = time.time()
        t.train()
        seconds, val = time.time() - t0, [(h["eval_loss"], h["epoch"]) for h in t.state.log_history if "eval_loss" in h]
        ev_args = R.TrainerFactory.build_eval_arguments(cfg, str(tmp))
        ev_args.remove_unused_columns = False
        ev = Trainer(model=model, args=ev_args, data_collator=col)
        R.quiet(ev)
        npz = {}
        for k in ("valid", "test"):
            npz |= {f"{k}_row": np.array(split[k]), f"{k}_true": np.array(part[k].y), f"{k}_score": np.array(ev.predict(part[k]).predictions).reshape(-1)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    mae = {k: float(np.abs(npz[f"{k}_true"] - npz[f"{k}_score"]).mean()) for k in ("valid", "test")}
    np.savez_compressed(out.with_suffix(".npz"), **npz)
    out.with_suffix(".tmp").write_text(json.dumps({"variant": variant, "split": split_name, "fold": fold, "shift": shift, "run_seed": seed, "new_lr": new_lr, "lr": lr, "best_valid_loss": min(val)[0],
                                                   "best_epoch": round(min(val)[1]), "epochs": len(val), "valid_mae": mae["valid"], "test_mae": mae["test"], "seconds": round(seconds, 1),
                                                   "precision": "bf16" if smiles else "fp32", "code_commit": code_commit()}))
    out.with_suffix(".tmp").rename(out)
    return mae["test"], seconds, len(val)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--split", default="ecfp_split")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--shifts", type=int, nargs="+", default=[0])
    ap.add_argument("--new-lr", type=float, default=1e-3)
    ap.add_argument("--lr", type=float, default=5e-5, help="everything else; 5e-5 is the benchmark's protocol, other values answer whether a tuned baseline would catch up")
    ap.add_argument("--out", required=True, help="folder inside results/")
    a = ap.parse_args()
    torch.set_num_threads(1)
    assert not torch.backends.cuda.matmul.allow_tf32, "TF32 is on: source scripts/env.sh"
    for s in a.shifts:
        for v in a.variants:
            for f in a.folds:
                out = RESULTS / a.out / a.split / v / f"{f}__{s}.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                lock = out.with_suffix(".lock")
                if out.exists():
                    continue
                try:
                    os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
                except FileExistsError:
                    continue
                try:
                    r = run(v, a.split, f, s, a.new_lr, out, a.lr)
                    print(f"[done] {v} {a.split} {f} {s} {r[0]:.4f} {r[1]:.0f}s {r[2]} epochs", flush=True)
                except Exception:
                    out.with_suffix(".error").write_text(traceback.format_exc())
                    print(f"[ERROR] {v} {f} {s}\n{traceback.format_exc()}", flush=True)
                finally:
                    lock.unlink(missing_ok=True)
    print("[worker finished]", flush=True)
