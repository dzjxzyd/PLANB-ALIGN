"""PepBERT-large: the authors' own model.py and weights. Only loading, tokenising and the pooling of their README are added."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import PEPBERT, THIRD

UNK, PAD, SOS, EOS, MASK = 0, 1, 2, 3, 4
DIM, MAX_RESIDUES = 320, 50  # position table: 52 = 50 residues + [SOS] + [EOS]
_vocab = json.loads((THIRD / "PepBERT-large/tokenizer.json").read_text())["model"]["vocab"]
TABLE = np.zeros(256, np.int64)  # letter code -> token id, everything unknown -> [UNK]
for _t, _i in _vocab.items():
    if len(_t) == 1:
        TABLE[ord(_t)] = _i


def load_pepbert(pretrained=True):
    spec = importlib.util.spec_from_file_location("pepbert_model", THIRD / "PepBERT-large/model.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pepbert_model"] = mod  # torch.compile looks the module up by name
    spec.loader.exec_module(mod)
    model = mod.build_transformer(src_vocab_size=len(_vocab), src_seq_len=MAX_RESIDUES + 2, d_model=DIM)
    if pretrained:  # otherwise the random start of build_transformer, for the control without pretraining
        state = torch.load(PEPBERT / "tmodel_17.pt", map_location="cpu", weights_only=True)["model_state_dict"]
        model.load_state_dict(state, strict=True)
    return model


def tokenize(seqs):
    """list of strings -> list of token id lists with [SOS] and [EOS]"""
    return [[SOS, *TABLE[np.frombuffer(s.encode("latin-1"), np.uint8)].tolist(), EOS] for s in seqs]


def ids_from_codes(codes):
    """(B, L) letter codes on the GPU, 0 = padding -> (B, L + 2) token ids with [SOS] and [EOS]: the same as pad(tokenize(...))"""
    table = torch.as_tensor(TABLE, device=codes.device).clone()
    table[0] = PAD
    n = (codes > 0).sum(1)
    ids = torch.full((codes.shape[0], codes.shape[1] + 2), PAD, dtype=torch.long, device=codes.device)
    ids[:, 0] = SOS
    ids[:, 1:-1] = table[codes.long()]
    ids[torch.arange(len(ids), device=codes.device), n + 1] = EOS
    return ids


def pad(ids):
    n = max(map(len, ids))
    return torch.tensor([x + [PAD] * (n - len(x)) for x in ids])


def pooled(model, ids):
    """(B, T) token ids -> (B, 320): mean over residues, without [SOS], [EOS] and [PAD]"""
    h = model.encode(ids, (ids != PAD)[:, None, None, :])
    m = ((ids != PAD) & (ids != SOS) & (ids != EOS)).unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1)


@torch.no_grad()
def embed(model, seqs, device="cuda", batch=4096):
    """Pooled vectors for many sequences, FP32, in input order; kept as float16 like the stored training vectors."""
    order = np.argsort([len(s) for s in seqs], kind="stable")
    out = torch.empty(len(seqs), DIM, dtype=torch.float16)
    for i in range(0, len(seqs), batch):
        idx = order[i:i + batch]
        out[torch.from_numpy(idx)] = pooled(model, pad(tokenize([seqs[j] for j in idx])).to(device)).half().cpu()
    return out
