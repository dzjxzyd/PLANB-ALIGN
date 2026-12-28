"""PeptideCLM-2 (mlm-small) encoder: same parameters, same names and same maths as the published ChemPepMTR.py, but faster.

The published module checks its rotary tables with several GPU-to-CPU synchronisations in every layer and always pads.
Here the tables are plain buffers, and there are two ways in:
  forward(input_ids, attention_mask)   padded batch, any precision (used for fine-tuning in FP32)
  packed(ids, pos, cu, longest)        all sequences of a batch glued together, FlashAttention, bf16/fp16 only (used for alignment)
tests/test_clm2.py compares both with the published code.
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

PAD, UNK, CLS, SEP, MASK = 0, 1, 2, 3, 4


def rotate(x, cos, sin):
    """Rotary position embedding on neighbouring pairs; computed in float32, returned in the type of x."""
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2).type_as(x)


# The two halves of a block, around the attention kernel. They take the weights as arguments, so that torch.compile has to
# translate them once per process and not once per layer and model.
def _before(x, cos, sin, heads: int, norm_w, norm_b, qkv_w):
    x = F.linear(F.layer_norm(x, norm_w.shape, norm_w, norm_b), qkv_w)
    q, k, v = x.unflatten(-1, (3, heads, -1)).unbind(-3)
    return rotate(q, cos, sin), rotate(k, cos, sin), v


def _after(x, a, p: float, training: bool, out_w, norm_w, norm_b, w1, b1, w2, b2):
    x = x + F.dropout(F.linear(a.flatten(-2), out_w), p, training)
    u, v = F.linear(F.layer_norm(x, norm_w.shape, norm_w, norm_b), w1, b1).chunk(2, -1)
    return x + F.dropout(F.linear(F.silu(u) * v, w2, b2), p, training)


_plain, _fast = (_before, _after), []


def halves(compiled):
    if compiled and not _fast:
        _fast.extend(torch.compile(f, dynamic=True) for f in _plain)
    return _fast if compiled else _plain


class Attention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.qkv_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.linear1 = nn.Linear(dim, 2 * hidden)
        self.linear2 = nn.Linear(hidden, dim)


class Block(nn.Module):
    def __init__(self, dim, heads, hidden, dropout):
        super().__init__()
        self.heads, self.p, self.compiled = heads, dropout, False
        self.attn_norm, self.attn = nn.LayerNorm(dim), Attention(dim)
        self.ffn_norm, self.ffn = nn.LayerNorm(dim), SwiGLU(dim, hidden)

    def before(self, x, cos, sin):
        n = self.attn_norm
        return halves(self.compiled)[0](x, cos, sin, self.heads, n.weight, n.bias, self.attn.qkv_proj.weight)

    def after(self, x, a):
        n, f = self.ffn_norm, self.ffn
        return halves(self.compiled)[1](x, a, self.p, self.training, self.attn.out_proj.weight, n.weight, n.bias, f.linear1.weight, f.linear1.bias, f.linear2.weight, f.linear2.bias)

    def forward(self, x, cos, sin, mask):
        q, k, v = (t.transpose(1, 2) for t in self.before(x, cos, sin))
        return self.after(x, F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2))

    def packed(self, x, cos, sin, cu, longest):
        q, k, v = self.before(x, cos, sin)
        a = torch.ops.aten._flash_attention_forward(q, k, v, cu, cu, longest, longest, 0.0, False, False)[0]
        return self.after(x, a)


class Stack(nn.Module):
    def __init__(self, blocks, dim, heads, hidden, dropout):
        super().__init__()
        self.blocks = nn.ModuleList(Block(dim, heads, hidden, dropout) for _ in range(blocks))
        self.norm = nn.LayerNorm(dim)


class CLM2(nn.Module):
    def __init__(self, cfg, dropout=0.1):
        super().__init__()
        self.cfg = dict(cfg)
        self.dim, self.max_len = cfg["embed_dim"], cfg["max_seq_len"]
        self.embed = nn.Embedding(cfg["vocab_size"], self.dim)
        self.transformer = Stack(cfg["num_blocks"], self.dim, cfg["num_heads"], cfg["ffn_hidden_dim"], dropout)
        self.sequence_head = nn.Linear(self.dim, cfg["output_dim"])
        hd = self.dim // cfg["num_heads"]
        angle = torch.outer(torch.arange(self.max_len).float(), 10000.0 ** (-torch.arange(0, hd, 2).float() / hd))
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)

    def compile(self):
        for b in self.transformer.blocks:
            b.compiled = True
        return self

    def forward(self, input_ids, attention_mask):
        """(B, T) token ids and 0/1 mask -> (B, T, C). Longer than max_len is an error, never a silent cut."""
        T = input_ids.shape[1]
        assert T <= self.max_len, f"{T} tokens, the model takes {self.max_len}"
        cos, sin = self.cos[:T, None], self.sin[:T, None]
        mask = attention_mask.bool()[:, None, None, :]
        x = self.embed(input_ids)
        for b in self.transformer.blocks:
            x = b(x, cos, sin, mask)
        return self.transformer.norm(x)

    def packed(self, ids, pos, cu, longest):
        """ids, pos: (N,) tokens of all sequences back to back and their positions; cu: (B+1,) int32 boundaries."""
        cos, sin = self.cos[pos][:, None], self.sin[pos][:, None]
        x = self.embed(ids)
        for b in self.transformer.blocks:
            x = b.packed(x, cos, sin, cu, longest)
        return self.transformer.norm(x)

    def pooled(self, input_ids, attention_mask):
        """(B, T) -> (B, C) mean over all real tokens. Under autocast the padding is squeezed out first (FlashAttention); in FP32 the rows
        are sorted by length and run in four parts, each padded to its own longest row. Both only save time: the maths is the same."""
        assert input_ids.shape[1] <= self.max_len, f"{input_ids.shape[1]} tokens, the model takes {self.max_len}"
        m, n = attention_mask.bool(), attention_mask.sum(1)
        if torch.is_autocast_enabled("cuda"):
            cu = F.pad(n.cumsum(0), (1, 0)).int()
            return self.packed_mean(self.packed(input_ids[m], (attention_mask.cumsum(1) - 1)[m], cu, input_ids.shape[1]), cu)
        order = n.argsort()
        out = [self.mean(self(input_ids[i, :k], attention_mask[i, :k]), attention_mask[i, :k]) for i in order.chunk(4) if (k := int(n[i].max()))]
        return torch.cat(out)[order.argsort()]

    @staticmethod
    def mean(x, attention_mask):
        """Mean over all real tokens, [CLS] and [SEP] included: the published mean_pool."""
        m = attention_mask.unsqueeze(-1).to(x.dtype)
        return (x * m).sum(1) / m.sum(1).clamp(min=1)

    @staticmethod
    def packed_mean(x, cu):
        n = (cu[1:] - cu[:-1]).long()
        seg = torch.repeat_interleave(torch.arange(len(n), device=x.device), n, output_size=x.shape[0])
        return torch.zeros(len(n), x.shape[1], device=x.device).index_add_(0, seg, x.float()) / n[:, None]


def load_clm2(path, dropout=0.1):
    """path: the published folder, or a checkpoint folder written by save_clm2."""
    path = Path(path)
    model = CLM2(json.loads((path / "config.json").read_text()), dropout)
    state = {k.removeprefix("model."): v for k, v in load_file(path / "model.safetensors").items()}
    missing, extra = model.load_state_dict(state, strict=False)
    extra = [k for k in extra if "rotary" not in k]
    assert not missing and not extra, (missing, extra)
    return model


def save_clm2(model, path, published):
    """Write in the published format, so that AutoModel.from_pretrained(path, trust_remote_code=True) also works."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    save_file({"model." + k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}, path / "model.safetensors", metadata={"format": "pt"})
    for f in ("config.json", "config.py", "ChemPepMTR.py", "__init__.py", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        (path / f).write_bytes((Path(published) / f).read_bytes())
