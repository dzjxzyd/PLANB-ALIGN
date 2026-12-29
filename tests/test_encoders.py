"""Both encoders give the published models' outputs. Needs the GPU (FlashAttention) and the downloaded weights."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import clm2, pepbert, smiles_tokenizer
from paths import BENCH, CLM2, PAIRS_RAW, THIRD


@pytest.fixture(scope="module")
def batch():
    a = pd.read_csv(BENCH / "nc-cpp_pampa/smiles.csv")["feature"].sample(24, random_state=0).tolist()
    b = pd.read_csv(BENCH / "toxicity/smiles.csv")["feature"].sample(24, random_state=0).tolist()
    return a + b + ["NCC(=O)O"]


@pytest.fixture(scope="module")
def published():
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CLM2, trust_remote_code=True)
    return tok, AutoModel.from_pretrained(CLM2, trust_remote_code=True, use_safetensors=True).cuda().eval()


@pytest.fixture(scope="module")
def mine():
    return clm2.load_clm2(CLM2).cuda().eval()


def test_tokenizer(batch, published):
    tok = smiles_tokenizer.load_tokenizer()
    ours = smiles_tokenizer.tokenize(tok, batch)
    assert ours == published[0](batch, truncation=False)["input_ids"]
    assert all(x[0] == clm2.CLS and x[-1] == clm2.SEP for x in ours)
    # the published vocabulary has no entry for two ring digits in a row ("12" in every tryptophan): [UNK], and nothing else is
    unknown = {s[a:b] for s, e in zip(batch, tok.encode_batch(batch)) for i, (a, b) in zip(e.ids, e.offsets) if i == clm2.UNK}
    assert unknown and all(u.isdigit() and len(u) == 2 for u in unknown), unknown


def test_padded_matches_published(batch, published, mine):
    tok, ref = published
    b = tok(batch, padding=True, truncation=False, return_tensors="pt").to("cuda")
    with torch.no_grad():
        r = ref(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
        h = mine(b["input_ids"], b["attention_mask"])
        m = b["attention_mask"].bool()
        assert (r.last_hidden_state[m] - h[m]).abs().max() < 2e-3
        assert (r.logits[m] - mine.sequence_head(h)[m]).abs().max() < 2e-3
        # the published mean_pool is the attention-mask mean, so it may be used directly
        assert torch.allclose(r.mean_pool, clm2.CLM2.mean(r.last_hidden_state, b["attention_mask"]), atol=1e-6)
        assert torch.allclose(r.mean_pool, clm2.CLM2.mean(h, b["attention_mask"]), atol=1e-3)


def test_packed_matches_padded(batch, mine):
    ids = smiles_tokenizer.tokenize(smiles_tokenizer.load_tokenizer(), batch)
    n = np.array([len(x) for x in ids])
    flat = torch.tensor(np.concatenate(ids)).cuda()
    pos = torch.tensor(np.concatenate([np.arange(k) for k in n])).cuda()
    cu = torch.tensor(np.r_[0, np.cumsum(n)], dtype=torch.int32).cuda()
    pad = torch.zeros(len(ids), n.max(), dtype=torch.long).cuda()
    for i, x in enumerate(ids):
        pad[i, :len(x)] = torch.tensor(x)
    with torch.no_grad():
        ref = clm2.CLM2.mean(mine(pad, pad != 0), pad != 0)
        with torch.autocast("cuda", torch.bfloat16):
            h = mine.packed(flat, pos, cu, int(n.max()))
        out = clm2.CLM2.packed_mean(h, cu)
    cos = torch.nn.functional.cosine_similarity(ref, out)
    assert cos.min() > 0.9995, cos.min()  # bf16 against FP32


@pytest.mark.parametrize("mode", ["fp32", "bf16"])
def test_pooled_of_the_evaluation(batch, mine, published, mode):
    """the vector that goes into the classification head, compiled, equals the published mean_pool; and so does its gradient"""
    tok, ref = published
    b = tok(batch, padding=True, truncation=False, return_tensors="pt").to("cuda")
    fast = clm2.load_clm2(CLM2).cuda().eval().compile()
    r = ref(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).mean_pool
    with torch.autocast("cuda", torch.bfloat16, enabled=mode == "bf16"):
        h = fast.pooled(b["input_ids"], b["attention_mask"])
    r.square().sum().backward()
    h.float().square().sum().backward()
    assert torch.nn.functional.cosine_similarity(r, h).min() > (0.9995 if mode == "bf16" else 0.999999)
    g, f = dict(ref.named_parameters()), dict(fast.named_parameters())
    worst = min(torch.nn.functional.cosine_similarity(g["model." + k].grad.flatten(), v.grad.float().flatten(), 0).item() for k, v in f.items() if v.grad is not None)
    ref.zero_grad()
    assert worst > (0.98 if mode == "bf16" else 0.9999), worst


def test_checkpoint_round_trip(batch, mine, tmp_path):
    from transformers import AutoModel
    clm2.save_clm2(mine, tmp_path / "m", CLM2)
    again = AutoModel.from_pretrained(tmp_path / "m", trust_remote_code=True, use_safetensors=True)
    a, b = dict(again.named_parameters()), dict(mine.named_parameters())
    assert len(a) == len(b) and all(torch.equal(a["model." + k].cpu(), v.cpu()) for k, v in b.items())


def test_pepbert_matches_readme():
    from tokenizers import Tokenizer
    model = pepbert.load_pepbert().cuda().eval()
    raw = Tokenizer.from_file(str(THIRD / "PepBERT-large/tokenizer.json"))
    seqs = ["KRKGFLGI", "ACDEFGHIKLMNPQRSTVWY", *pd.read_parquet(PAIRS_RAW, columns=["Reference sequence"])["Reference sequence"].iloc[:30]]
    got = pepbert.embed(model, seqs)
    with torch.no_grad():
        for s, g in zip(seqs, got):
            ids = torch.tensor([[raw.token_to_id("[SOS]"), *raw.encode(s).ids, raw.token_to_id("[EOS]")]]).cuda()
            ref = model.encode(ids, torch.ones((1, 1, 1, ids.size(1)), dtype=torch.int64).cuda())[:, 1:-1].mean(1)[0].cpu()
            assert (ref - g.float()).abs().max() < 2e-3


def test_token_cache():
    """the cache of the evaluation returns what direct tokenisation returns, for rows asked in any order and for every SMILES model"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
    import run_bench as R
    x = pd.read_csv(BENCH / "nc-antifungal/smiles.csv")["feature"].tolist()[:60]
    tok = smiles_tokenizer.load_tokenizer()
    calls = []

    def tokenize(s):
        calls.append(len(s))
        return smiles_tokenizer.tokenize(tok, [R.M.canonical(v) for v in s])
    direct = tokenize(x)
    a = R.tokens("B0", "nc-antifungal", x, range(0, 40), tokenize)
    b = R.tokens("B1", "nc-antifungal", x, range(59, 19, -1), tokenize)
    assert a == {i: direct[i] for i in range(40)} and b == {i: direct[i] for i in range(20, 60)}
    assert calls == [60, 40, 20]  # rows 20 to 39 were not tokenised again
