"""Mutants, modified peptides, random spellings and the rule against benchmark molecules."""
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import dedup
import variants as V

SEQS = ["MEPDVGILDLVLSLQLMCYVYKMLLLNRINYFDGRLI", "GGGGGGGGGGG", "ACDEFGHIKLMNPQRSTVWY", "WWPPHHMMCCAAGG", "KL"]


def codes(seqs, width=50):
    out = np.zeros((len(seqs), width), np.uint8)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = np.frombuffer(s.encode(), np.uint8)
    return out


def test_training_mutants():
    rng, seq = np.random.default_rng(0), codes(SEQS)
    m = V.mutants(seq, 4000, rng)
    assert m.shape == (len(SEQS), 4000, 50)
    changed = m != seq[:, None]
    assert ((m > 0) == (seq > 0)[:, None]).all()  # same length, no gap
    assert np.isin(m[m > 0], V.LETTERS).all()
    n = changed.sum(2)
    assert set(np.unique(n)) == {1, 2}
    assert abs((n[0] == 2).mean() - 0.5) < 0.03
    # for a sequence with many eligible residues: half of the substitutions similar by choice, plus the random ones that happen to be
    old, new = np.broadcast_to(seq[0], m[0].shape)[changed[0]], m[0][changed[0]]
    sim = np.mean([any(chr(a) in g and chr(b) in g for g in V.GROUPS) for a, b in zip(old, new)])
    assert 0.5 < sim < 0.6
    # nothing similar exists in poly-glycine: all substitutions fall back to random ones and hit every position
    assert (changed[1].any(0)[:11]).all()


def test_single_mutants():
    rng = np.random.default_rng(0)
    for s in SEQS:
        for similar in (True, False):
            m = V.single_mutants(s, 20, rng, similar)
            assert len(set(m)) == len(m) <= 20
            for x in m:
                d = [(a, b) for a, b in zip(s, x) if a != b]
                assert len(x) == len(s) and len(d) == 1
                assert not similar or any(d[0][0] in g and d[0][1] in g for g in V.GROUPS)
    assert len(V.single_mutants(SEQS[0], 20, rng, True)) == 20
    assert V.single_mutants(SEQS[1], 20, rng, True) == []


def centres(m):
    return dict(Chem.FindMolChiralCenters(m, useLegacyImplementation=False))


def test_d_residue_and_n_methyl():
    rng = np.random.default_rng(0)
    for s in ["ACDEFGHIKLMNPQRSTVWY", "KLAVIF", "GGAGG"]:
        base = Chem.MolFromSequence(s)
        flat = Chem.MolToSmiles(base, isomericSmiles=False)
        for _ in range(10):
            d = Chem.MolFromSmiles(V.d_residue(s, rng))
            assert Chem.MolToSmiles(d, isomericSmiles=False) == flat and Chem.MolToSmiles(d) != Chem.MolToSmiles(base)
            fix = d.GetSubstructMatch(base, useChirality=False)
            assert len(fix) == base.GetNumAtoms()
            m = Chem.MolFromSmiles(V.n_methyl(s, rng))
            assert m.GetNumAtoms() == base.GetNumAtoms() + 1
            amide = Chem.MolFromSmarts("[CX3](=O)[NX3;H0;!R]([CH3])[CX4]")
            assert len(m.GetSubstructMatches(amide)) == 1
            assert len(centres(m)) == len(centres(base))
    # exactly one centre is inverted
    d, base = Chem.MolFromSmiles(V.d_residue("AAAAAA", rng)), Chem.MolFromSequence("AAAAAA")
    assert sorted(centres(d).values()) == ["R"] + ["S"] * 5 and sorted(centres(base).values()) == ["S"] * 6
    assert V.d_residue("GGG", rng) is None and V.n_methyl("GPP", rng) is None


def test_random_smiles():
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(Chem.MolFromSequence("KLAVIFWY")))  # never straight from MolFromSequence, see random_smiles
    out = [V.random_smiles(mol, np.random.default_rng(i)) for i in range(50)]
    assert len(set(out)) > 45 and {Chem.CanonSmiles(x) for x in out} == {Chem.MolToSmiles(mol)}
    assert V.random_smiles(mol, np.random.default_rng(3)) == out[3]  # reproducible
    rng = np.random.default_rng(0)
    for i in range(200):  # longer peptides, read from SMILES: every spelling is the same molecule
        smi = Chem.MolToSmiles(Chem.MolFromSequence("".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), 40))))
        assert Chem.CanonSmiles(V.random_smiles(Chem.MolFromSmiles(smi), rng)) == smi


def test_benchmark_molecules_are_kept_out():
    bench = dedup.benchmark_molecules()
    forbidden = {x for v in bench.values() for x in v}
    assert None not in forbidden and len(bench["nc-cpp_pampa"]) == 6970
    mol = Chem.MolFromSmiles(bench["nc-cpp_pampa"][0])
    other = Chem.MolToRandomSmilesVect(mol, 5, randomSeed=1)  # other spellings of the same molecule must be caught too
    assert dedup.keep(other, forbidden) == [False] * 5
    assert dedup.keep(["CCO", "not a molecule"], forbidden) == [True, False]
