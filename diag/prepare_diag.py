"""Fixed inputs of the diagnostics E1 to E4, made once from the 20,000 held-out pairs and the 2,000 held-out retention molecules: data/diag/."""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.variants import d_residue, n_methyl, random_smiles, single_mutants
from model import pepbert
from model.clm2 import MASK
from model.smiles_tokenizer import load_tokenizer, tokenize
from paths import DATA
from train.batches import Flat

SEED, N_MUT, N_E3 = 0, 20, 2000


def codes(seqs):
    out = np.zeros((N_MUT, 50), np.uint8)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = np.frombuffer(s.encode(), np.uint8)
    return out, len(seqs)


def mutate(arg):
    seq, k = arg
    rng = np.random.default_rng([SEED, 2, k])
    return codes(single_mutants(seq, N_MUT, rng, True)), codes(single_mutants(seq, N_MUT, rng, False))


def modify(arg):
    seq, k = arg
    rng = np.random.default_rng([SEED, 3, k])
    return d_residue(seq, rng), n_methyl(seq, rng)


if __name__ == "__main__":
    out = DATA / "diag"
    out.mkdir(exist_ok=True)
    held = np.random.default_rng([SEED, 1]).permutation(np.load(DATA / "pairs/held.npy"))  # random groups of 1,000 for E1; the first 2,000 for E3
    np.save(out / "held.npy", held)
    seq = np.load(DATA / "pairs/seq.npy", mmap_mode="r")
    seqs = [bytes(seq[i][seq[i] > 0]).decode() for i in held]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as p:
        mut = p.map(mutate, list(zip(seqs, range(len(seqs)))), chunksize=200)
        mod = p.map(modify, list(zip(seqs[:N_E3], range(N_E3))), chunksize=50)
    model = pepbert.load_pepbert().cuda().eval()
    for j, name in enumerate(("similar", "random")):
        c, n = np.stack([m[j][0] for m in mut]), np.array([m[j][1] for m in mut])
        flat, vec = torch.from_numpy(c.reshape(-1, 50)), []
        with torch.no_grad():
            for i in range(0, len(flat), 8192):
                vec.append(pepbert.pooled(model, pepbert.ids_from_codes(flat[i:i + 8192].cuda())).half().cpu())
        np.save(out / f"mut_{name}_h.npy", torch.cat(vec).view(len(c), N_MUT, -1).numpy())
        np.save(out / f"mut_{name}_n.npy", n)
    tok = load_tokenizer()
    assert all(a and b for a, b in mod)
    e3 = {"d": tokenize(tok, [m[0] for m in mod]), "nme": tokenize(tok, [m[1] for m in mod]), "smiles_d": [m[0] for m in mod], "smiles_nme": [m[1] for m in mod],
          "other": (np.arange(N_E3) + 1 + np.random.default_rng([SEED, 4]).integers(0, N_E3 - 1, N_E3)).__mod__(N_E3).tolist()}  # a random different peptide
    (out / "e3.json").write_text(json.dumps(e3))
    from rdkit import Chem
    ret, val, e4 = Flat(DATA / "retention", "smi"), np.load(DATA / "retention/val.npy"), {"ids": [], "at": []}
    for i in val:
        rng = np.random.default_rng([SEED, 5, int(i)])
        x = np.array(tok.encode(random_smiles(Chem.MolFromSmiles(ret.text(i)), rng)).ids)
        e4["ids"].append(x.tolist())
        e4["at"].append((1 + rng.permutation(len(x) - 2)[:int((len(x) - 2) * 0.15)]).tolist())
    (out / "e4.json").write_text(json.dumps(e4))
    n = np.load(out / "mut_similar_n.npy")
    print(f"held-out peptides {len(held)}; with 20 different similar mutants {(n == N_MUT).mean():.3f}, with none {(n == 0).mean():.4f}; masked retention tokens {sum(map(len, e4['at']))}")
