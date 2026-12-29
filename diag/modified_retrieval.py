"""Does the alignment carry over to modified peptides? (extra analysis after the final report)

The vector of a modified peptide's SMILES looks for its own natural-analogue sequence among all distinct analogue sequences of the data set.
Control: the plain linear, unmodified peptide of the same sequence. A C-terminal amide (last letter X in fasta.csv) is dropped from the sequence;
molecules with any other X have no complete natural analogue and are left out, as are sequences longer than PepBERT's 50 residues.
  python -m diag.modified_retrieval B1 B1-noRet       -> results/modified_retrieval.csv
"""
import sys
from pathlib import Path

import pandas as pd
import torch
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diag.diagnostics import encode, load_run
from eval.bench_models import canonical
from model import pepbert
from model.smiles_tokenizer import load_tokenizer, tokenize
from paths import BENCH, RESULTS, RUNS



def macrocycle(smiles):
    m = Chem.MolFromSmiles(smiles)  # keep the molecule alive while its ring list is read
    return any(len(r) > 12 for r in m.GetRingInfo().AtomRings())


tok, bert, rows = load_tokenizer(), pepbert.load_pepbert().cuda().eval(), []
for tag in sys.argv[1:]:
    enc, heads = load_run(RUNS / tag / "final")
    enc.eval()
    for d in ("nc-cpp_pampa", "nc-hemolytic", "nc-antibacterial"):
        seq = pd.read_csv(BENCH / d / "fasta.csv")["feature"].astype(str).str.replace(r"X$", "", regex=True)
        q = pd.DataFrame({"seq": seq, "smiles": [canonical(s) for s in pd.read_csv(BENCH / d / "smiles.csv")["feature"]]})
        q = q[~q["seq"].str.contains("[^ACDEFGHIKLMNPQRSTVWY]") & q["seq"].str.len().between(2, 50)].reset_index(drop=True)
        q["plain"] = [Chem.MolToSmiles(Chem.MolFromSequence(s)) for s in q["seq"]]
        q["ring"] = [macrocycle(s) for s in q["smiles"]]
        names = sorted(set(q["seq"]))
        place = {s: i for i, s in enumerate(names)}
        own = torch.tensor([place[s] for s in q["seq"]], device="cuda")
        with torch.no_grad():
            z_a = heads.z_a(pepbert.embed(bert, names).cuda())
            for kind, part in (("natural linear peptide", q.index), ("modified peptide", q.index[q["smiles"] != q["plain"]]), ("of these, macrocycles", q.index[(q["smiles"] != q["plain"]) & q["ring"]])):
                if len(part) < 50:
                    continue
                at = torch.tensor(part.to_numpy(), device="cuda")
                sim = heads.z_s(encode(enc, tokenize(tok, q.loc[part, "plain" if kind.startswith("nat") else "smiles"].tolist()))) @ z_a.T
                mine = sim.gather(1, own[at, None]).squeeze(1)
                rank = (sim > mine[:, None]).sum(1)
                rows.append({"run": tag, "dataset": d, "input": kind, "molecules": len(part), "sequences": len(names), "top1": 100 * (rank == 0).float().mean().item(),
                             "top10": 100 * (rank < 10).float().mean().item(), "cos_own": mine.mean().item(), "cos_random": sim.mean().item()})
t = pd.DataFrame(rows)
t.to_csv(RESULTS / "modified_retrieval.csv", index=False)
print(t.round(3).to_string(index=False))
