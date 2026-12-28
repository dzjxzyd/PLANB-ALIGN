"""Mutated sequences (hard negatives, diagnostic E2), random SMILES spellings, and modified peptides (diagnostic E3)."""
import numpy as np
from rdkit import Chem

LETTERS = np.frombuffer(b"ACDEFGHIKLMNPQRSTVWY", np.uint8)
GROUPS = ["ILV", "DE", "KR", "NQ", "ST", "FY"]  # pairs that count as "similar"
INDEX = np.full(256, -1, np.int64)
INDEX[LETTERS] = np.arange(20)
PARTNERS = np.zeros((20, 2), np.int64)  # similar residues of every residue (index), padded by repeating
N_PARTNERS = np.zeros(20, np.int64)
for g in GROUPS:
    for a in g:
        p = [INDEX[ord(b)] for b in g if b != a]
        N_PARTNERS[INDEX[ord(a)]] = len(p)
        PARTNERS[INDEX[ord(a)]] = (p * 2)[:2]


def mutants(seq, n, rng):
    """seq: (B, W) letter codes, 0 = padding. -> (B, n, W): each mutant differs from its row at 1 or 2 positions (evenly often);
    every substitution is a similar one with probability 1/2 (where the peptide has such a residue), otherwise a random one."""
    m = np.repeat(seq, n, 0)
    rows = np.arange(len(m))
    length = (m > 0).sum(1)
    free = m > 0
    for k in range(2):
        on = np.ones(len(m), bool) if k == 0 else (rng.random(len(m)) < 0.5) & (length > 1)
        idx = np.where(m > 0, INDEX[m], 0)
        ok_sim = free & (N_PARTNERS[idx] > 0)
        similar = (rng.random(len(m)) < 0.5) & ok_sim.any(1)
        pos = np.where(np.where(similar[:, None], ok_sim, free), rng.random(m.shape), -1.0).argmax(1)  # a uniformly random allowed position
        old = idx[rows, pos]
        new = np.where(similar, PARTNERS[old, rng.integers(0, 2, len(m)) % np.maximum(N_PARTNERS[old], 1)], (old + rng.integers(1, 20, len(m))) % 20)
        m[rows[on], pos[on]] = LETTERS[new[on]]
        free[rows[on], pos[on]] = False
    return m.reshape(len(seq), n, -1)


def single_mutants(seq, n, rng, similar):
    """Up to n different sequences that differ from seq (a string) at exactly one position."""
    pairs = [(i, b) for i, a in enumerate(seq) for b in (next((g for g in GROUPS if a in g), "") if similar else "ACDEFGHIKLMNPQRSTVWY") if b != a]
    pick = rng.permutation(len(pairs))[:n]
    return [seq[:i] + b + seq[i + 1:] for i, b in (pairs[j] for j in pick)]


def random_smiles(mol, rng):
    """One random spelling: the same as MolToSmiles(mol, doRandom=True), but with an explicit seed.

    mol must come from MolFromSmiles. On a molecule straight from MolFromSequence, RDKit 2025.9.6 writes a wrong stereocentre in
    more than 10 % of the random spellings (its canonical spelling is right); tests/test_variants.py keeps an eye on this."""
    return Chem.MolToRandomSmilesVect(mol, 1, randomSeed=int(rng.integers(1, 2 ** 31 - 1)))[0]


def _backbone(mol, name):
    return {a.GetPDBResidueInfo().GetResidueNumber(): a.GetIdx() for a in mol.GetAtoms() if a.GetPDBResidueInfo().GetName().strip() == name}


def d_residue(seq, rng):
    """SMILES of the peptide with the alpha carbon of one random residue inverted (L to D). None if there is only glycine."""
    where = [i for i, a in enumerate(seq, 1) if a != "G"]
    if not where:
        return None
    mol = Chem.MolFromSequence(seq)
    mol.GetAtomWithIdx(_backbone(mol, "CA")[int(rng.choice(where))]).InvertChirality()
    return Chem.MolToSmiles(mol)


def n_methyl(seq, rng):
    """SMILES of the peptide with a methyl group on one random backbone amide N (not proline, not the N-terminus)."""
    where = [i for i, a in enumerate(seq, 1) if i > 1 and a != "P"]
    if not where:
        return None
    mol = Chem.RWMol(Chem.MolFromSequence(seq))
    n = _backbone(mol, "N")[int(rng.choice(where))]
    mol.AddBond(n, mol.AddAtom(Chem.Atom(6)), Chem.BondType.SINGLE)
    Chem.SanitizeMol(mol)
    return Chem.MolToSmiles(mol)
