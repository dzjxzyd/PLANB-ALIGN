"""Which molecules must not be used for training: everything in the five non-canonical benchmark sets (evaluation rules, section 9)."""
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import BENCH, NONCANON

RDLogger.DisableLog("rdApp.*")


def canonical(smiles):
    m = Chem.MolFromSmiles(smiles)
    return None if m is None else Chem.MolToSmiles(m)


def benchmark_molecules():
    """data set -> list of canonical SMILES, in file order"""
    return {d: [canonical(s) for s in pd.read_csv(BENCH / d / "smiles.csv")["feature"]] for d in NONCANON}


def keep(smiles, forbidden):
    """-> list of True/False: readable by RDKit and not a benchmark molecule, whatever way it is spelled"""
    c = [canonical(s) for s in smiles]
    return [x is not None and x not in forbidden for x in c]
