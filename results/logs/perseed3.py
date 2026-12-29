import json, os, numpy as np
R = "/workspace/planb/results/runs/"
tot = {}
for d in ["nc-antibacterial", "nc-hemolytic", "nc-cpp_pampa", "antiviral", "antiparasitic", "hemolytic", "toxicity", "nonfouling", "antimicrobial_E_coli_mic", "hemolytic_hc50"]:
    print(d)
    for m in ("P", "B0", "B1", "B1-noRet"):
        if not os.path.exists(f"{R}{m}/{d}__0.json"): continue
        r = [json.load(open(f"{R}{m}/{d}__{k}.json")) for k in range(5)]
        key, c = ("roc-auc", 100) if "roc-auc" in r[0]["test"] else ("mae", 1)
        sec = [x.get("seconds", x.get("train_seconds")) for x in r]
        tot[m] = tot.get(m, 0) + sum(s or 0 for s in sec)
        print(f"   {m:9s} n {r[0]['n']} test {[round(c * x['test'][key], 3 if c == 1 else 1) for x in r]}  valid {[round(c * x['valid'][key], 3 if c == 1 else 1) for x in r]}  best epoch {[x['best_epoch'] for x in r]} of {[x['epochs'] for x in r]}  s {[round(s) if s else s for s in sec]}")
print(tot)
print(sorted(r[0].keys()))
