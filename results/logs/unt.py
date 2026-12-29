import json, glob, collections, numpy as np
r = collections.defaultdict(list)
for f in glob.glob("/workspace/planb/results/probe/untrained/*.json"):
    x = json.load(open(f)); r[x["dataset"]].append([x[k] for k in ("a_to_a", "a_to_s", "s_to_s", "s_to_a")])
for d, v in r.items(): print(f"{d:28s} splits {len(v)}  letters->letters {np.mean(v,0)[0]:.3f}  letters->SMILES {np.mean(v,0)[1]:.3f}  SMILES->SMILES {np.mean(v,0)[2]:.3f}  SMILES->letters {np.mean(v,0)[3]:.3f}")
