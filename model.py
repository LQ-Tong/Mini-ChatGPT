"""
A small GPT (decoder-only transformer), written from scratch.
It is the same design as ChatGPT's models, just thousands of times smaller.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 100     # number of different characters in the text
    block_size: int = 256     # context length: how many previous characters the model can look at
    n_layer: int = 6          # number of transformer blocks stacked on top of each other
    n_head: int = 6           # attention heads per block
    n_embd: int = 384         # size of the vector that represents each character
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    """
    Each character looks back at all earlier characters and decides which ones matter.
    "Causal" = it may only look at the past, never the future (otherwise predicting the next
    character would be cheating).
    """

    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)   # queries, keys and values in one go
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape                                    # batch, time (sequence length), channels
        q, k, v = self.qkv(x).split(C, dim=2)
        # split the channels into several heads, so each head can focus on a different relationship
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        # attention(q, k, v) = softmax(q @ k^T / sqrt(d)) @ v, with a mask hiding future positions.
        # PyTorch's built-in version does exactly this, but faster and with less memory.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)    # put the heads back together
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    """After attention gathers information, a small feed-forward network processes each position."""

    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd), nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd), nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """One transformer block: attention + MLP, each with layer norm and a residual (skip) connection."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # "communicate": look at other characters
        x = x + self.mlp(self.ln2(x))    # "compute": think about what was gathered
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)   # what character is it?
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)   # where is it in the sequence?
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)  # a score for every possible next character
        self.head.weight = self.tok_emb.weight                          # weight tying: saves parameters, helps a bit
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        x = self.ln_f(self.blocks(x))
        logits = self.head(x)                                    # (B, T, vocab_size)
        loss = None
        if targets is not None:
            # At every position, predict the next character. Cross-entropy, like any classifier.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Write text one character at a time, feeding each new character back in."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]             # only the last block_size characters fit
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)   # scores for the next character only
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")      # forbid all but the top-k choices
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)   # sample, don't always pick the max
            idx = torch.cat([idx, next_id], dim=1)
        return idx


class CharTokenizer:
    """Turns text into numbers and back. One number per character."""

    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    def encode(self, s):
        unk = self.stoi.get(" ", 0)
        return [self.stoi.get(c, unk) for c in s]   # unknown characters become a space

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)
