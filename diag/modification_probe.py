"""Two extra diagnostics for question Q2 (not in the plan). They look at h_s, the vector that the downstream tasks use, not at the
projected vector z_s that E3 looks at.

  probe   can a linear classifier tell a peptide from its copy with one D residue, or with one N-methyl? 2,000 held-out peptides,
          half of the peptides for fitting, the other half for testing (AUC, chance 50)
  mlm     masked-token loss on modified peptides (1,000 ChEMBL, 1,000 CREMP molecules from HELM-BERT's files; never used for training)

  python -m diag.modification_probe B0 B1/final B1-noRet/final      -> results/modification_probe.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.variants import random_smiles
from diag.diagnostics import encode, load_run
from model import clm2
from model.smiles_tokenizer import load_tokenizer
from paths import CLM2, DATA, RESULTS, RUNS, THIRD
from train.batches import Flat


def modified_peptides():
    tok, ids, at, src = load_tokenizer(), [], [], []
    for k, f in enumerate(("chembl", "cremp")):
        s = pd.read_csv(THIRD / f"HELM-BERT/data/mlm/{f}_deduplicated.csv", usecols=["normalized_smiles"], low_memory=False)["normalized_smiles"].dropna().sample(1000, random_state=0)
        for i, x in enumerate(s):
            rng = np.random.default_rng([k, i])
            t = np.array(tok.encode(random_smiles(Chem.MolFromSmiles(x), rng)).ids)
            ids.append(t)
            at.append(1 + rng.permutation(len(t) - 2)[:int((len(t) - 2) * 0.15)])
            src.append(k)
    return ids, at, np.array(src)


if __name__ == "__main__":
    e3, held, tok = json.loads((DATA / "diag/e3.json").read_text()), np.load(DATA / "diag/held.npy"), Flat(DATA / "pairs", "tok")
    n = len(e3["d"])
    inputs = {"self": [np.array(tok[i], np.int64) for i in held[:n]], "d": e3["d"], "nme": e3["nme"]}
    ids, at, src = modified_peptides()
    rows = []
    for tag in sys.argv[1:]:
        enc = clm2.load_clm2(CLM2).cuda() if tag == "B0" else load_run(RUNS / tag)[0]
        enc.eval()
        h = {k: encode(enc, v).float().cpu().numpy() for k, v in inputs.items()}
        row = {"model": tag.split("/")[0]}
        for k in ("d", "nme"):
            fit, test = slice(0, n // 2), slice(n // 2, n)
            y = np.r_[np.zeros(n // 2), np.ones(n // 2)]
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(np.r_[h["self"][fit], h[k][fit]], y)
            row[f"probe_auc_{k}"] = round(100 * roc_auc_score(y, m.decision_function(np.r_[h["self"][test], h[k][test]])), 2)
        x = [t.copy() for t in ids]
        for t, a in zip(x, at):
            t[a] = clm2.MASK
        with torch.no_grad():
            _, parts = encode(enc, x, masks=at)
            for k, name in enumerate(("chembl", "cremp")):
                loss = hit = count = 0
                for part, logits in parts:
                    truth = torch.tensor(np.concatenate([ids[i][at[i]] for i in part]), device="cuda")
                    mine = torch.tensor(np.concatenate([np.full(len(at[i]), src[i] == k) for i in part]), device="cuda")
                    loss += float(F.cross_entropy(logits[mine], truth[mine], reduction="sum"))
                    hit += int((logits.argmax(1) == truth)[mine].sum())
                    count += int(mine.sum())
                row |= {f"mlm_loss_{name}": round(loss / count, 4), f"mlm_accuracy_{name}": round(hit / count, 4)}
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "modification_probe.csv", index=False)
