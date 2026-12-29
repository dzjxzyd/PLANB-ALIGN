"""One vector per residue that describes the real monomer, for peptides given as HELM (single chain, at most one ring).

Blocks: flags (what is modified and where the ring closes), desc (RDKit descriptors, standardised over the library), morgan (hashed substructure counts).
Structures come from the benchmark's monomer library; nothing here looks at a label.
  python -m data.monomers      prints the flags of well-known monomers and the coverage of nc-cpp_pampa
"""
import functools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import BENCH, THIRD

RDLogger.DisableLog("rdApp.*")
SDF = THIRD / "PepBenchmark/src/pepbenchmark/parser/monomers_merged.sdf"
MONOMER_FLAGS = ["modified", "D", "N without H", "N-methyl", "no side chain on C-alpha", "beta or longer backbone", "cap"]
PLACE_FLAGS = ["ring through R1", "ring through R2", "ring through R3", "inside the ring"]
DESC = ["heavy atoms", "logP", "refractivity", "TPSA", "H donors", "H acceptors", "rotatable bonds", "aromatic rings", "aliphatic rings", "sp3 fraction", "charge", "halogens"]
L_FORM, D_FORM = (Chem.MolFromSmarts(s) for s in ("[NX3][C@@H]([#6])C(=O)", "[NX3][C@H]([#6])C(=O)"))
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256, includeChirality=True)


def flags(m, kind):
    """m: monomer with [1*] on the backbone nitrogen and [2*] on the carbonyl carbon"""
    r = {a.GetIsotope(): a for a in m.GetAtoms() if a.GetAtomicNum() == 0}
    out = dict.fromkeys(MONOMER_FLAGS, 0)
    out["modified"], out["cap"] = int(kind != "natural"), int(1 not in r or 2 not in r)
    out["D"] = int(m.HasSubstructMatch(D_FORM, useChirality=True) and not m.HasSubstructMatch(L_FORM, useChirality=True))
    if 1 in r:
        n = r[1].GetNeighbors()[0]
        if n.GetAtomicNum() == 7:
            heavy = [a for a in n.GetNeighbors() if a.GetAtomicNum() > 0]
            out["N without H"] = int(len(heavy) >= 2)
            out["N-methyl"] = int(any(a.GetAtomicNum() == 6 and a.GetDegree() == 1 for a in heavy))
            if 2 in r:
                path = Chem.GetShortestPath(m, n.GetIdx(), r[2].GetNeighbors()[0].GetIdx())
                out["beta or longer backbone"] = int(len(path) > 3)
                out["no side chain on C-alpha"] = int(len(path) == 3 and m.GetAtomWithIdx(path[1]).GetTotalNumHs() == 2)
    return [out[k] for k in MONOMER_FLAGS]


def descriptors(m):
    m = Chem.DeleteSubstructs(m, Chem.MolFromSmarts("[#0]"))
    Chem.SanitizeMol(m)
    return [m.GetNumHeavyAtoms(), Crippen.MolLogP(m), Crippen.MolMR(m), rdMolDescriptors.CalcTPSA(m), rdMolDescriptors.CalcNumHBD(m), rdMolDescriptors.CalcNumHBA(m),
            rdMolDescriptors.CalcNumRotatableBonds(m), rdMolDescriptors.CalcNumAromaticRings(m), rdMolDescriptors.CalcNumAliphaticRings(m), rdMolDescriptors.CalcFractionCSP3(m),
            Chem.GetFormalCharge(m), sum(a.GetAtomicNum() in (9, 17, 35, 53) for a in m.GetAtoms())]


@functools.lru_cache(None)
def library():
    """symbol -> (flags, descriptors, Morgan counts)"""
    sym, F, S, G = [], [], [], []
    for m in Chem.SDMolSupplier(str(SDF)):
        if m is None:
            continue
        Chem.AssignStereochemistryFrom3D(m) if m.GetNumConformers() and m.GetConformer().Is3D() else None
        sym.append(str(m.GetProp("m_abbr"))), F.append(flags(m, m.GetProp("m_type"))), S.append(descriptors(m)), G.append(np.minimum(MORGAN.GetCountFingerprintAsNumPy(m), 3))
    S = np.array(S, float)
    S = np.clip((S - S.mean(0)) / S.std(0), -5, 5)
    return {k: (np.array(f, float), s, g.astype(float)) for k, f, s, g in zip(sym, F, S, G)}


def parse(helm):
    """-> list of monomer symbols, array (residues, 4) of place flags"""
    chain, link = helm.split("$")[:2]
    assert "|" not in chain and "|" not in link, helm
    names = [x.strip("[]") for x in re.fullmatch(r"\w+\{(.*)\}", chain).group(1).split(".")]
    place = np.zeros((len(names), 4))
    if link:
        a, b = re.fullmatch(r"\w+,\w+,(\d+:R\d)-(\d+:R\d)", link).groups()
        at = []
        for x in (a, b):
            i, r = x.split(":R")
            place[int(i) - 1, int(r) - 1] = 1
            at.append(int(i) - 1)
        place[min(at):max(at) + 1, 3] = 1
    return names, place


def vectors(helms, blocks):
    """-> list of arrays (residues, dim), one per molecule, in the order of the HELM strings"""
    lib, out = library(), []
    for h in helms:
        names, place = parse(h)
        part = {"flags": np.concatenate([np.stack([lib[n][0] for n in names]), place], 1), "desc": np.stack([lib[n][1] for n in names]), "morgan": np.stack([lib[n][2] for n in names])}
        out.append(np.concatenate([part[b] for b in blocks], 1).astype(np.float32))
    return out


if __name__ == "__main__":
    lib = library()
    print(f"{'':10s}" + " | ".join(MONOMER_FLAGS))
    for k in ("L", "dL", "meL", "Me_dL", "P", "dP", "G", "meG", "Bn_Gly", "Bal(3-Me)", "bHph", "T", "Ser_tBu", "ac", "-pip", "am", "Mono115", "2Nal", "Abu", "D_Abu"):
        print(f"{k:10s}", lib[k][0].astype(int).tolist(), np.round(lib[k][1][[0, 1, 4]], 1).tolist())
    h, f = (pd.read_csv(BENCH / "nc-cpp_pampa" / x)["feature"].astype(str) for x in ("helm.csv", "fasta.csv"))
    v = vectors(h, ["flags", "desc", "morgan"])
    assert all(len(a) == len(b) for a, b in zip(v, f)), "one vector per letter"
    flat = np.concatenate(v)
    print("molecules", len(v), "vector size", v[0].shape[1], "| share of residues with each flag", dict(zip(MONOMER_FLAGS + PLACE_FLAGS, flat[:, :11].mean(0).round(2).tolist())))
    # do the vectors separate molecules that share a natural-analogue sequence?
    key = [(q, a.tobytes()) for q, a in zip(f, v)]
    print("distinct sequences", f.nunique(), "| distinct with flags", len({(q, a[:, :11].tobytes()) for q, a in zip(f, v)}), "| distinct with everything", len(set(key)), "| distinct SMILES",
          pd.read_csv(BENCH / "nc-cpp_pampa/smiles.csv")["feature"].nunique())
