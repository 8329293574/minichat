"""Tiny GPT (decoder-only transformer), pure PyTorch."""
import math
from dataclasses import dataclass, asdict
import torch, torch.nn as nn, torch.nn.functional as F

PRESETS = {  # n_layer, n_head, n_embd, block_size
    "tiny":   dict(n_layer=4,  n_head=4,  n_embd=128, block_size=256),   # ~1-2M params, CPU friendly
    "mini":   dict(n_layer=4,  n_head=4,  n_embd=256, block_size=128),   # ~4M params, CPU ok, best for small fact sets
    "small":  dict(n_layer=6,  n_head=6,  n_embd=384, block_size=256),   # ~12M
    "medium": dict(n_layer=8,  n_head=8,  n_embd=512, block_size=512),   # ~30M
    "large":  dict(n_layer=12, n_head=12, n_embd=768, block_size=512),   # ~90M (GPU needed)
}


@dataclass
class GPTConfig:
    vocab_size: int = 2000
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    block_size: int = 256
    dropout: float = 0.1

    def dict(self):
        return asdict(self)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(c.n_embd), nn.LayerNorm(c.n_embd)
        self.qkv = nn.Linear(c.n_embd, 3 * c.n_embd, bias=False)
        self.proj = nn.Linear(c.n_embd, c.n_embd, bias=False)
        self.mlp = nn.Sequential(nn.Linear(c.n_embd, 4 * c.n_embd, bias=False), nn.GELU(),
                                 nn.Linear(4 * c.n_embd, c.n_embd, bias=False))
        self.n_head, self.drop = c.n_head, c.dropout
        self.resid = nn.Dropout(c.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.drop if self.training else 0.0)
        x = x + self.resid(self.proj(y.transpose(1, 2).reshape(B, T, C)))
        return x + self.resid(self.mlp(self.ln2(x)))


class GPT(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab_size, c.n_embd)
        self.pos = nn.Embedding(c.block_size, c.n_embd)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.ln_f = nn.LayerNorm(c.n_embd)
        self.head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight") or n.endswith("mlp.2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.drop(self.tok(idx) + self.pos(torch.arange(T, device=idx.device)))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:  # targets == -100 are ignored (user tokens masked)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new=200, temperature=0.8, top_k=40, top_p=0.95,
                 repetition_penalty=1.1, stop_id=None):
        """Yields one token id at a time."""
        self.eval()
        for _ in range(max_new):
            ctx = idx[:, -self.c.block_size:]
            logits = self(ctx)[0][0, -1].float()
            if repetition_penalty != 1.0:
                seen = torch.unique(ctx[0])
                l = logits[seen]
                logits[seen] = torch.where(l > 0, l / repetition_penalty, l * repetition_penalty)
            keep = logits[stop_id].clone() if stop_id is not None else None
            logits[:4] = -float("inf")  # never sample pad/user/assistant
            if stop_id is not None:
                logits[stop_id] = keep  # <|end|> stays allowed
            if temperature <= 0:
                nxt = logits.argmax()
            else:
                logits = logits / temperature
                if top_k:
                    v, _ = torch.topk(logits, min(top_k, logits.numel()))
                    logits[logits < v[-1]] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                if top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    cum = sp.cumsum(0)
                    sp[cum - sp > top_p] = 0
                    probs = torch.zeros_like(probs).scatter_(0, si, sp)
                    probs /= probs.sum()
                nxt = torch.multinomial(probs, 1)[0]
            idx = torch.cat([idx, nxt.view(1, 1)], dim=1)
            yield int(nxt)
            if stop_id is not None and int(nxt) == stop_id:
                return
