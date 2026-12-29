import json, numpy as np
R = "/workspace/planb/results/runs/"
for d in ["nc-antibacterial", "nc-hemolytic", "nc-cpp_pampa", "antiviral", "antiparasitic", "hemolytic", "toxicity", "nonfouling"]:
    print(d)
    for m in ("B0", "B1"):
        r = [json.load(open(f"{R}{m}/{d}__{k}.json")) for k in range(5)]
        key, c = ("roc-auc", 100) if "roc-auc" in r[0]["test"] else ("mae", 1)
        print(f"   {m}  test {[round(c * x['test'][key], 3 if c == 1 else 1) for x in r]}  valid {[round(c * x['valid'][key], 3 if c == 1 else 1) for x in r]}  best epoch {[x['best_epoch'] for x in r]} of {[x['epochs'] for x in r]}  best val loss {[round(min(x['val_loss']), 3) for x in r]}")
