import json, glob
for r in "ab":
    o = json.load(open(f"/workspace/planb/results/checks/rep_official_{r}/esm__antimicrobial_E_coli_mic__1.json")); print("official", r, repr(o["valid"]["mse"]), repr(o["test"]["mae"]))
for r in ("rep_own_a", "rep_own_b", "own_det", "own"):
    w = json.load(open(f"/workspace/planb/results/checks/{r}/ESM2-8M/antimicrobial_E_coli_mic__1.json")); print("own", r, repr(w["valid"]["mse"]), repr(w["test"]["mae"]), len(w["val_loss"]), w["best_epoch"], [round(v, 6) for v in w["val_loss"][:6]])
o = json.load(open("/workspace/planb/results/checks/official_det/esm__antimicrobial_E_coli_mic__1.json")); print("official det (first)", repr(o["valid"]["mse"]), repr(o["test"]["mae"]))
