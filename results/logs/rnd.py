import numpy as np, time
from rdkit import Chem, rdBase
print("rdkit", rdBase.rdkitVersion)
rng = np.random.default_rng(0)
seqs = ["".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), 30)) for _ in range(60)]
def prep_none(s): return Chem.MolFromSequence(s)
def prep_smiles(s): return Chem.MolFromSmiles(Chem.MolToSmiles(Chem.MolFromSequence(s)))
def prep_stereo(s):
    m = Chem.MolFromSequence(s); Chem.AssignStereochemistry(m, cleanIt=True, force=True); return m
def prep_rings(s):
    m = Chem.MolFromSequence(s); Chem.GetSymmSSSR(m); return m
def prep_clear(s):
    m = Chem.MolFromSequence(s)
    for a in m.GetAtoms(): a.SetMonomerInfo(None) if False else None
    return Chem.Mol(m)
write = {"doRandom": lambda m, k: Chem.MolToSmiles(m, doRandom=True), "RandomVect": lambda m, k: Chem.MolToRandomSmilesVect(m, 1, randomSeed=k + 1)[0], "canonical=False": lambda m, k: Chem.MolToSmiles(m, canonical=False),
         "rooted": lambda m, k: Chem.MolToSmiles(m, rootedAtAtom=int(rng.integers(m.GetNumAtoms())))}
for pn, p in [("MolFromSequence", prep_none), ("via SMILES", prep_smiles), ("AssignStereochemistry", prep_stereo), ("SSSR", prep_rings)]:
    for wn, w in write.items():
        bad = tot = flat = 0; t = time.time()
        for s in seqs:
            m = p(s); ref = Chem.MolToSmiles(m); ref0 = Chem.MolToSmiles(m, isomericSmiles=False)
            for k in range(5):
                r = Chem.MolFromSmiles(w(m, k)); tot += 1
                bad += Chem.MolToSmiles(r) != ref; flat += Chem.MolToSmiles(r, isomericSmiles=False) != ref0
        print(f"{pn:24s} {wn:16s} different molecule {bad}/{tot}, different graph {flat}/{tot}")
