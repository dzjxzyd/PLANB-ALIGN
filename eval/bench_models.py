"""The models that go through PepBenchmark, each as encoder + pooled vector + the head that ESM2 uses."""
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import clm2, pepbert, smiles_tokenizer
from paths import CLM2, HF, RUNS

RDLogger.DisableLog("rdApp.*")


class Head(nn.Module):
    """Same layers as Hugging Face's EsmClassificationHead: dropout, dense, tanh, dropout, output. ESM2 sets the dropout rate to 0."""

    def __init__(self, dim, outputs, p=0.0):
        super().__init__()
        self.dense, self.dropout, self.out_proj = nn.Linear(dim, dim), nn.Dropout(p), nn.Linear(dim, outputs)
        for m in (self.dense, self.out_proj):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))


class Classifier(nn.Module):
    def __init__(self, encoder, dim, regression, head=None):
        super().__init__()
        self.encoder, self.regression = encoder, regression
        self.classifier = head or Head(dim, 1 if regression else 2)

    def forward(self, input_ids, attention_mask, labels=None):
        h = self.encoder(input_ids, attention_mask)
        with torch.autocast("cuda", enabled=False):  # the head stays in FP32 when the encoder runs in bf16
            logits = self.classifier(h.float())
        out = {}
        if labels is not None:
            out["loss"] = F.mse_loss(logits.squeeze(-1), labels.float()) if self.regression else F.cross_entropy(logits, labels)
        out["logits"] = logits
        return out


class EsmPooled(nn.Module):
    def __init__(self, esm):
        super().__init__()
        self.esm = esm

    def forward(self, ids, mask):
        return self.esm(ids, attention_mask=mask).last_hidden_state[:, 0]  # <cls>, as in the official head


class PepBertPooled(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.core = pepbert.load_pepbert(pretrained)
        self.core.projection_layer = nn.Identity()  # masked-LM output layer, not used here

    def forward(self, ids, mask):
        return pepbert.pooled(self.core, ids)


class Clm2Pooled(nn.Module):
    def __init__(self, folder, pretrained=True):
        super().__init__()
        self.core = (clm2.load_clm2(folder) if pretrained else clm2.CLM2(json.loads((folder / "config.json").read_text()))).compile()
        self.core.sequence_head = nn.Identity()

    def forward(self, ids, mask):
        return self.core.pooled(ids, mask)


def canonical(smiles):
    m = Chem.MolFromSmiles(smiles)
    return smiles if m is None else Chem.MolToSmiles(m)


SMILES_MODELS = {"B0": CLM2, "B0-scratch": CLM2}  # every other tag is a folder in runs/: B1 -> runs/B1/final/encoder
# "-scratch": the same network with random weights, a control for what pretraining is worth. Both networks start from the authors' own initialisation.


def input_column(tag):
    return "fasta" if tag in ("P", "P-scratch", "ESM2-8M") else "smiles"


def checkpoint(tag):
    return {"P": "dzjxzyd/PepBERT-large-UniParc:tmodel_17.pt", "ESM2-8M": "facebook/esm2_t6_8M_UR50D",
            "B0": "aaronfeller/peptideclm-2-mlm-small", "P-scratch": "random", "B0-scratch": "random"}.get(tag, f"runs/{tag}/final/encoder")


def build(tag, regression):
    """-> model, function(list of inputs) -> list of token id lists, padding id"""
    if tag == "ESM2-8M":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        # built by the official class first, so that the head starts from the same random numbers as in the official runner
        off = AutoModelForSequenceClassification.from_pretrained(HF / "esm2_t6_8M_UR50D", num_labels=1 if regression else 2)
        head = Head(off.config.hidden_size, off.config.num_labels, off.config.hidden_dropout_prob)
        head.load_state_dict(off.classifier.state_dict())
        tok = AutoTokenizer.from_pretrained(HF / "esm2_t6_8M_UR50D")
        return Classifier(EsmPooled(off.esm), off.config.hidden_size, regression, head), lambda x: tok(x, truncation=False)["input_ids"], tok.pad_token_id
    if tag in ("P", "P-scratch"):
        return Classifier(PepBertPooled(tag == "P"), pepbert.DIM, regression), pepbert.tokenize, pepbert.PAD
    folder = SMILES_MODELS.get(tag, RUNS / tag / "final/encoder")
    tok = smiles_tokenizer.load_tokenizer()
    enc = Clm2Pooled(folder, not tag.endswith("-scratch"))
    return Classifier(enc, enc.core.dim, regression), lambda x: smiles_tokenizer.tokenize(tok, [canonical(s) for s in x]), clm2.PAD
