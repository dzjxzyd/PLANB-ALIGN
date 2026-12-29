"""Residue vectors of modified peptides (data/monomers.py) and the model that reads them (eval/run_residue.py). Needs the GPU machine's folders, no GPU."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
from data.monomers import MONOMER_FLAGS, library, parse, vectors
from paths import BENCH


def on(symbol):
    return {n for n, v in zip(MONOMER_FLAGS, library()[symbol][0]) if v}


def test_flags():
    assert on("L") == set() and on("P") == {"N without H"} and on("G") == {"no side chain on C-alpha"}
    assert on("dL") == {"modified", "D"} and on("dP") == {"modified", "D", "N without H"}
    assert on("meL") == {"modified", "N without H", "N-methyl"} and on("Me_dL") == on("meL") | {"D"}
    assert on("Bn_Gly") == {"modified", "N without H", "no side chain on C-alpha"}  # peptoid: the side chain sits on the nitrogen
    assert on("Bal(3-Me)") == {"modified", "beta or longer backbone"} and "cap" in on("ac") and "cap" in on("am")


def test_ring():
    names, place = parse("PEPTIDE1{ac.[dP].[meL].T.L}$PEPTIDE1,PEPTIDE1,4:R3-5:R2$$V2.0")
    assert names == ["ac", "dP", "meL", "T", "L"]
    assert place.tolist() == [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 0, 1]]
    assert parse("PEPTIDE1{A.L}$$$V2.0")[1].sum() == 0


def test_one_vector_per_letter():
    q = pd.DataFrame({c: pd.read_csv(BENCH / "nc-cpp_pampa" / f"{c}.csv")["feature"].astype(str) for c in ("helm", "fasta")}).sample(300, random_state=0)
    v = vectors(q["helm"], ["flags", "desc", "morgan"])
    assert [len(a) for a in v] == q["fasta"].str.len().tolist() and all(np.isfinite(a).all() for a in v)


def test_new_layer_changes_nothing_at_the_start():
    """all variants start at the same function: PepBERT on the letters, with the same head"""
    import run_residue as Q
    out = []
    for dim in (0, 279):
        Q.R.set_seed(1)
        m = Q.ResidueRegressor(dim, pretrained=True).eval()
        rows = [{"input_ids": Q.pepbert.tokenize([s])[0], "extra": np.random.default_rng(0).normal(size=(len(s), dim)).astype(np.float32), "labels": 0.0} for s in ("XPLTLL", "GF", "AAAAKWX")]
        b = Q.collate(rows)
        assert b["extra"][1, 0].abs().sum() == 0 and b["extra"][1, 3:].abs().sum() == 0  # [SOS], [EOS] and padding stay zero
        with torch.no_grad():
            out.append(m(b["input_ids"], b["extra"])["logits"])
    assert torch.equal(*out)
    with torch.no_grad():
        h = Q.pepbert.pooled(m.encoder.core, b["input_ids"])
        assert torch.allclose(h, m.encoder(b["input_ids"], b["extra"]))
