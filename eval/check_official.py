"""Alignment checks 1 and 3 of the evaluation rules: PepBenchmark's own runners, untouched.

  check_official.py esm <data set> <fold>     ESM2-8M fine-tuning (FP32, paper settings)
  check_official.py rf <fold>                 random forest on ECFP6, nc-cpp_pampa, ecfp_split
One JSON per run in results/checks/official/.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import BENCH, HF, RESULTS, THIRD, is_regression, split_type

sys.path.insert(0, str(THIRD / "PepBenchmark/src"))
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from pepbenchmark.dataset_manager.single_dataset import SinglePeptideDatasetManager

kind = sys.argv[1]
dataset, fold = ("nc-cpp_pampa", int(sys.argv[2])) if kind == "rf" else (sys.argv[2], int(sys.argv[3]))
out = RESULTS / "checks" / os.environ.get("PLANB_OUT", "official")
out.mkdir(parents=True, exist_ok=True)
tmp = Path("/dev/shm/planb_official") / f"{kind}_{dataset}_{fold}_{os.getpid()}"
task = "regression" if is_regression(dataset) else "binary_classification"
t0 = time.time()
if kind == "esm":
    import torch
    from pepbenchmark.model.plm_model import build_plm_model
    torch.set_num_threads(1)
    assert not torch.backends.cuda.matmul.allow_tf32, "TF32 is on: source scripts/env.sh"
    if os.environ.get("PLANB_DETERMINISTIC"):
        torch.use_deterministic_algorithms(True)
    ds = SinglePeptideDatasetManager(dataset, official_feature_names=["fasta", "label"], dataset_dir=str(BENCH))
    runner = build_plm_model(model_type="plm", dataset=ds, task_type=task, model_name=str(HF / "esm2_t6_8M_UR50D"), epochs=50,
                             batch_size=64, learning_rate=5e-5, weight_decay=0, early_stopping_patience=5, base_dir=str(tmp))
    r = runner.run(run_seed=42 + fold, fold_seed=fold, split_type=split_type(dataset))
else:
    from pepbenchmark.model.fp_model import build_fp_model
    ds = SinglePeptideDatasetManager(dataset, official_feature_names=["ecfp6", "label"], dataset_dir=str(BENCH))
    runner = build_fp_model("rf", model_name="rf", dataset=ds, task_type=task, fingerprint_type="ecfp6")
    r = runner.run(run_seed=42 + fold, fold_seed=fold, split_type=split_type(dataset), base_dir=str(tmp))
res = {"kind": kind, "dataset": dataset, "fold": fold, "run_seed": 42 + fold, "test": r.test_metrics, "valid": r.valid_metrics,
       "n": [r.train_samples, r.valid_samples, r.test_samples], "seconds": time.time() - t0}
(out / f"{kind}__{dataset}__{fold}.json").write_text(json.dumps(res, default=float))
shutil.rmtree(tmp, ignore_errors=True)
print("[done]", kind, dataset, fold, {k: round(float(v), 4) for k, v in r.test_metrics.items() if k in ("roc-auc", "mae")}, f"{time.time()-t0:.0f}s", flush=True)
