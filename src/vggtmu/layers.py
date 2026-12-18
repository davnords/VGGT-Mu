import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sparse import sparse_attention


class LinearKMaskedBias(nn.Linear):
    """QKV projection whose key bias is masked out (DINOv3)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        mask = torch.ones_like(self.bias)
        mask[self.out_features // 3 : 2 * self.out_features // 3] = 0
        self.register_buffer("bias_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias * self.bias_mask.to(self.bias.dtype))


def rope_apply(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qk_norm: bool = False) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = LinearKMaskedBias(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        head_dim = dim // num_heads
        self.q_norm = nn.LayerNorm(head_dim) if qk_norm else None
        self.k_norm = nn.LayerNorm(head_dim) if qk_norm else None
        self.sparse = None  # (tokens per frame, key budget, seed) while the trunk runs sparse global attention

    def heads(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, ...]:
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:  # rotate the patch tokens, which come last
            sin, cos = rope
            p = N - sin.shape[-2]
            q = torch.cat([q[:, :, :p], rope_apply(q[:, :, p:].float(), sin, cos).to(q.dtype)], dim=2)
            k = torch.cat([k[:, :, :p], rope_apply(k[:, :, p:].float(), sin, cos).to(k.dtype)], dim=2)
        return q, k, v

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        B, N, C = x.shape
        if self.sparse is not None:
            x = sparse_attention(*self.heads(x, rope), *self.sparse)
        else:
            x = F.scaled_dot_product_attention(*self.heads(x, rope))
        return self.proj(x.transpose(1, 2).reshape(B, N, C))

    def query(self, x: torch.Tensor, kv: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Attention of the tokens ``x`` to cached keys and values (see ``Block.kv``) and to themselves."""
        B, N, C = x.shape
        q, k, v = self.heads(x)
        x = F.scaled_dot_product_attention(q, torch.cat([kv[0], k], dim=2), torch.cat([kv[1], v], dim=2))
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1e-5) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), init_values))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Block(nn.Module):
    """Pre-norm transformer block with layer scale."""

    def __init__(self, dim: int, num_heads: int, qk_norm: bool = False) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, qk_norm)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, 4 * dim)
        self.ls2 = LayerScale(dim)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x), rope))
        return x + self.ls2(self.mlp(self.norm2(x)))

    def kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys and values of the tokens ``x``, for later queries."""
        _, k, v = self.attn.heads(self.norm1(x))
        return k.contiguous(), v.contiguous()

    def query(self, x: torch.Tensor, kv: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x = x + self.ls1(self.attn.query(self.norm1(x), kv))
        return x + self.ls2(self.mlp(self.norm2(x)))


class StepGates(nn.Module):
    """Per-channel gates from the loop interval (t, t_next), starting at identity (Deja View)."""

    def __init__(self, dim: int, hidden: int = 64, num_gates: int = 3) -> None:
        super().__init__()
        half = hidden // 2
        self.register_buffer("freqs", torch.exp(-math.log(10000.0) * torch.arange(half).float() / half))
        self.proj = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, num_gates * dim))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t[..., None] * self.freqs
        emb = torch.cat([args[..., 0, :].cos(), args[..., 0, :].sin(), args[..., 1, :].cos(), args[..., 1, :].sin()], -1)
        return self.proj(emb) + 1


class GatedBlock(Block):
    """A block shared across loop steps: x = s_out * (x + s_attn * attn + s_mlp * mlp)."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__(dim, num_heads, qk_norm=True)
        self.depth_scale = StepGates(dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor, rope=None) -> torch.Tensor:
        s_attn, s_mlp, s_out = self.depth_scale(t).chunk(3, dim=-1)
        x = x + s_attn * self.ls1(self.attn(self.norm1(x), rope))
        x = x + s_mlp * self.ls2(self.mlp(self.norm2(x)))
        return s_out * x

    def query(self, x: torch.Tensor, t: torch.Tensor, kv: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        s_attn, s_mlp, s_out = self.depth_scale(t).chunk(3, dim=-1)
        x = x + s_attn * self.ls1(self.attn.query(self.norm1(x), kv))
        x = x + s_mlp * self.ls2(self.mlp(self.norm2(x)))
        return s_out * x


class RopeEmbedding(nn.Module):
    """Axial 2D RoPE with coordinates normalized by the longer side."""

    def __init__(self, dim: int, num_heads: int, base: float = 100.0) -> None:
        super().__init__()
        d = dim // num_heads
        self.register_buffer("periods", base ** (2 * torch.arange(d // 4, dtype=torch.float32) / (d // 2)))

    def forward(self, H: int, W: int) -> tuple[torch.Tensor, torch.Tensor]:
        kw = dict(device=self.periods.device, dtype=torch.float32)
        s = max(H, W)
        coords = torch.stack(torch.meshgrid(torch.arange(0.5, H, **kw) / s, torch.arange(0.5, W, **kw) / s, indexing="ij"), -1)
        angles = 2 * math.pi * (2 * coords.flatten(0, 1) - 1)[:, :, None] / self.periods
        angles = angles.flatten(1, 2).tile(2)
        return angles.sin(), angles.cos()
