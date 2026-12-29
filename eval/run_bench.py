"""Fine-tune models on PepBenchmark with the shared protocol (evaluation rules, section 3).

Own code: model wrapper, data set, collator. The training arguments come from the benchmark's own TrainerFactory.
  run_bench.py --models B0 B1 --datasets q10 [--folds 0 1 2 3 4]
Several processes can work through the same list; a lock file marks a run as taken. Each run writes
results/runs/<model>/<data set>__<fold>.json and .npz (labels and predictions of the validation and test part).
"""
import argparse
import datetime
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import BENCH, BENCH_COMMIT, NATURAL, NONCANON, Q10, RESULTS, THIRD, code_commit, is_regression, split_type

sys.path.insert(0, str(THIRD / "PepBenchmark/src"))
import numpy as np
import pandas as pd
import torch
from transformers import EarlyStoppingCallback, PrinterCallback, ProgressCallback, Trainer

import bench_models as M
from pepbenchmark.model.plm_model import PLMConfig, RuntimeSettings, TrainerFactory, TrainingSettings, build_task_adapter
from pepbenchmark.utils.seed import set_seed

SETS = {"q10": Q10, "natural": NATURAL, "noncanonical": NONCANON, "all": NATURAL + NONCANON}
CHECK = ["nonfouling", "antiviral", "antimicrobial_E_coli_mic"]
SETS["check"] = CHECK


class Rows(torch.utils.data.Dataset):
    def __init__(self, ids, y):
        self.ids, self.y = ids, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "labels": self.y[i]}


class Collate:
    def __init__(self, pad):
        self.pad = pad

    def __call__(self, rows):
        n = max(len(r["input_ids"]) for r in rows)
        ids = torch.full((len(rows), n), self.pad)
        mask = torch.zeros(len(rows), n, dtype=torch.long)
        for i, r in enumerate(rows):
            k = len(r["input_ids"])
            ids[i, :k] = torch.tensor(r["input_ids"])
            mask[i, :k] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": torch.tensor([r["labels"] for r in rows])}


def quiet(trainer):
    trainer.remove_callback(ProgressCallback)
    trainer.remove_callback(PrinterCallback)


def load(dataset, column, fold):
    x = pd.read_csv(BENCH / dataset / f"{column}.csv")["feature"].tolist()
    y = pd.read_csv(BENCH / dataset / "label.csv")["feature"].tolist()
    split = json.loads((BENCH / dataset / f"{split_type(dataset)}.json").read_text())[f"seed_{fold}"]
    assert len(x) == len(y)
    return x, y, split


TOKENS = {}  # token ids kept between the runs of one process: tokenising the large sets takes minutes


def tokens(tag, dataset, x, rows, tokenize):
    """{row: token ids}; every model that reads SMILES uses the same tokenizer, a model that reads letters has its own"""
    have = TOKENS.setdefault(("smiles" if M.input_column(tag) == "smiles" else tag, dataset), {})
    new = [i for i in rows if i not in have]
    have.update(zip(new, tokenize([x[i] for i in new])))
    return {i: have[i] for i in rows}


def run(tag, dataset, fold, precision, lr, protocol, out, shift=0):
    seed, reg = 42 + fold + shift, is_regression(dataset)
    assert precision != "fp32" or not torch.backends.cuda.matmul.allow_tf32, "TF32 is on: source scripts/env.sh"
    task = build_task_adapter("regression" if reg else "binary_classification")
    cfg = PLMConfig(model_name=tag, task_type=task.task_type, runtime=RuntimeSettings(bf16=precision == "bf16"),
                    training=TrainingSettings(learning_rate=lr))  # the class defaults are the paper's settings
    x, y, split = load(dataset, M.input_column(tag), fold)
    set_seed(seed)
    model, tokenize, pad = M.build(tag, reg)
    if tag.startswith("P") and dataset in NONCANON:  # --analogues: PepBERT takes 50 residues, a few analogue sequences are longer
        x = [v[:50] for v in x]
    used = sorted({i for part in split.values() for i in part})
    ids = tokens(tag, dataset, x, used, tokenize)
    y = [task.encode_label(v) for v in y]
    part = {k: Rows([ids[i] for i in split[k]], [y[i] for i in split[k]]) for k in ("train", "valid", "test")}
    collate, tmp = Collate(pad), Path("/dev/shm/planb_eval") / f"{tag.replace('/', '_')}__{dataset}__{fold}__{os.getpid()}"
    try:
        t = Trainer(model=model, args=TrainerFactory.build_training_arguments(cfg, str(tmp), seed), train_dataset=part["train"],
                    eval_dataset=part["valid"], compute_metrics=task.prediction_to_metrics, data_collator=collate,
                    callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.training.early_stopping_patience)])
        quiet(t)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        t.train()
        seconds = time.time() - t0
        val = [(h["eval_loss"], h["epoch"]) for h in t.state.log_history if "eval_loss" in h]
        ev = Trainer(model=model, args=TrainerFactory.build_eval_arguments(cfg, str(tmp)), data_collator=collate)
        quiet(ev)
        score, npz = {}, {}
        for k in ("valid", "test"):
            truth = np.array(part[k].y)
            pred, prob = task.logits_to_predictions(np.array(ev.predict(part[k]).predictions))
            score[k] = {m: float(v) for m, v in task.evaluate(y_true=truth, preds=pred, probs=prob).items()}
            npz |= {f"{k}_row": np.array(split[k]), f"{k}_true": truth, f"{k}_score": prob}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # this run's own checkpoints
    longest = max(map(len, ids.values()))
    res = {"model_tag": tag, "checkpoint": M.checkpoint(tag), "input_mode": "letters" if M.input_column(tag) == "fasta" else "smiles",
           "dataset": dataset, "task": task.task_type, "split_type": split_type(dataset), "run_seed": seed, "fold_seed": fold,
           "valid": score["valid"], "test": score["test"], "n": [len(part[k]) for k in ("train", "valid", "test")],
           "best_epoch": round(min(val)[1]), "epochs": len(val), "val_loss": [v for v, _ in val], "max_len_tokens": longest + 5,
           "truncated_frac": 0.0, "protocol": protocol, "lr": lr, "precision": precision, "tf32": torch.backends.cuda.matmul.allow_tf32, "code_commit": code_commit(),
           "pepbench_commit": BENCH_COMMIT, "date": datetime.date.today().isoformat(), "train_seconds": round(seconds, 1),
           "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    np.savez_compressed(out.with_suffix(".npz"), **npz)
    out.with_suffix(".tmp").write_text(json.dumps(res))
    out.with_suffix(".tmp").rename(out)
    return score["test"]["mae" if reg else "roc-auc"], seconds, len(val)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", default=["q10"], help="names, or one of " + " ".join(SETS))
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--protocol", default="exact")
    ap.add_argument("--out", default="runs", help="folder inside results/")
    ap.add_argument("--seed-shift", type=int, default=0, help="added to the run seed; for repeats of the same splits, which go to another --out folder")
    ap.add_argument("--analogues", action="store_true", help="models that read letters also get the non-canonical sets, as the natural-analogue sequences of fasta.csv")
    a = ap.parse_args()
    assert (a.seed_shift == 0 and not a.analogues) or a.out != "runs", "extra runs must not mix with the runs of the protocol"
    torch.set_num_threads(1)
    if os.environ.get("PLANB_DETERMINISTIC"):  # only for the alignment check
        torch.use_deterministic_algorithms(True)
    names = [d for x in a.datasets for d in SETS.get(x, [x])]
    size = {d: sum(1 for _ in open(BENCH / d / "label.csv")) for d in names}
    # PepBERT and ESM2 read letters, so they skip the non-canonical sets; long jobs first, so that parallel workers end together
    jobs = [(m, d, f) for m in a.models for d in sorted(size, key=size.get, reverse=True) for f in a.folds
            if a.analogues or not (M.input_column(m) == "fasta" and d in NONCANON)]
    for tag, d, f in jobs:
        out = RESULTS / a.out / tag / f"{d}__{f}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        lock = out.with_suffix(".lock")
        if out.exists():
            continue
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        try:
            v, sec, ep = run(tag, d, f, a.precision, a.lr, a.protocol, out, a.seed_shift)
            print(f"[done] {tag} {d} {f} {v:.4f} {sec:.0f}s {ep} epochs", flush=True)
        except Exception:
            out.with_suffix(".error").write_text(traceback.format_exc())
            print(f"[ERROR] {tag} {d} {f}\n{traceback.format_exc()}", flush=True)
        finally:
            lock.unlink(missing_ok=True)
    print("[worker finished]", flush=True)
