"""Model dekoderowy w stylu Llama (RMSNorm, RoPE, SwiGLU, tied embeddings), napisany od zera."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 65_536
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 1792
    ctx: int = 2048
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5

    def as_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(x.dtype)


def rope_tables(head_dim: int, ctx: int, theta: float, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(ctx, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv)  # (ctx, head_dim/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, Dh); polowki (parzyste/nieparzyste pary jako dwie polowki wektora)
    T = x.shape[2]
    x1, x2 = x.float().chunk(2, dim=-1)
    c, s = cos[:T][None, None], sin[:T][None, None]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n_heads = cfg.n_heads
        d = cfg.d_model
        self.attn_norm = RMSNorm(d, cfg.norm_eps)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.mlp_norm = RMSNorm(d, cfg.norm_eps)
        self.gate_up = nn.Linear(d, 2 * cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, d, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).view(B, T, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        g, u = self.gate_up(self.mlp_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


class LM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0 and (cfg.d_model // cfg.n_heads) % 2 == 0
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        cos, sin = rope_tables(cfg.d_model // cfg.n_heads, cfg.ctx, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        # skalowanie wyjsc warstw rezydualnych (GPT-2): std / sqrt(2 L)
        for b in self.blocks:
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * cfg.n_layers))
            nn.init.normal_(b.down.weight, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def n_params(self) -> tuple[int, int]:
        """(cialo bez embeddingow, razem z tied embeddingami)."""
        total = sum(p.numel() for p in self.parameters())
        return total - self.emb.weight.numel(), total

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        for b in self.blocks:
            x = b(x, self.rope_cos, self.rope_sin)
        return self.final_norm(x)

    def loss_sum(self, ids: torch.Tensor, targets: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
        """Suma -ln p po wszystkich celach (nat), logity liczone porcjami, zeby nie trzymac (B*T, V) naraz."""
        h = self.hidden(ids).reshape(-1, self.cfg.d_model)
        t = targets.reshape(-1)
        total = h.new_zeros((), dtype=torch.float32)
        for i in range(0, h.shape[0], chunk):
            logits = (h[i : i + chunk] @ self.emb.weight.t()).float()
            total = total + F.cross_entropy(logits, t[i : i + chunk], reduction="sum")
        return total

    def forward(self, ids: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Srednia strata na token (nat), do treningu."""
        return self.loss_sum(ids, targets) / targets.numel()

    def per_token_nll(self, ids: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        h = self.hidden(ids).reshape(-1, self.cfg.d_model)
        t = targets.reshape(-1)
        out = []
        for i in range(0, h.shape[0], 4096):
            logits = (h[i : i + 4096] @ self.emb.weight.t()).float()
            out.append(F.cross_entropy(logits, t[i : i + 4096], reduction="none"))
        return torch.cat(out).view_as(targets)
