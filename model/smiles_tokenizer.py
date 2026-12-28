"""The published PeptideCLM-2 tokenizer (tokenizer.json), used directly through the tokenizers library: no length limit, no truncation."""
import sys
from pathlib import Path

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import CLM2


def load_tokenizer():
    t = Tokenizer.from_file(str(CLM2 / "tokenizer.json"))
    t.no_truncation()
    t.no_padding()
    return t


def tokenize(tok, smiles):
    """list of SMILES -> list of token id lists with [CLS] and [SEP]"""
    return [e.ids for e in tok.encode_batch(smiles, add_special_tokens=True)]
