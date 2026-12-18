# Adapted from ASAP-3R (https://github.com/ry-lu/asap3r, commit 68ef588, asap3r/improved_attention.py).
#
# MIT License
#
# Copyright (c) 2026 The ASAP-3R Authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""ASAP-3R sparse attention over the global tokens of whole frames."""

import importlib.util
from dataclasses import dataclass
from functools import lru_cache

import torch

MIN_KEYS = 1000  # fewest sampled keys per query, so shorter inputs keep enough keys
SEED = 31  # loop step i samples with seed SEED + i, so runs are reproducible


@dataclass
class SparseAttention:
    """When and how the global attention runs sparse.

    ``budget``: sampled keys per query, as a fraction of all tokens. ``min_frames``: inputs with fewer frames run dense,
    since sparse attention is not faster there and costs accuracy.
    """

    budget: float = 0.02
    min_frames: int = 1000

    def __post_init__(self) -> None:
        if not 0 < self.budget <= 1:
            raise ValueError(f"budget must be in (0, 1], got {self.budget}")

    def applies(self, images: torch.Tensor) -> bool:
        """Whether a forward pass on these (B, N, 3, H, W) images runs sparse: enough frames, on a GPU with Triton."""
        return images.shape[1] >= self.min_frames and images.is_cuda and supported(images.device)


@lru_cache(maxsize=None)
def supported(device: torch.device) -> bool:
    """The kernels need Triton (shipped with the Linux CUDA builds of PyTorch)."""
    return importlib.util.find_spec("triton") is not None


@lru_cache(maxsize=16)
def _key_order(num_tokens: int, tokens_per_frame: int, device: torch.device) -> tuple[torch.Tensor, int]:
    """Token ids in the order the kernels read keys, sampled candidates first and camera tokens last, and the count of
    candidates."""
    ids = torch.arange(num_tokens, device=device)
    is_camera = ids % tokens_per_frame == 0
    return torch.cat([ids[~is_camera], ids[is_camera]]), int((~is_camera).sum())


def sparse_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, tokens_per_frame: int, budget: float, seed: int = SEED
) -> torch.Tensor:
    """Attention of q, k, v (B, H, N, D) with scale D^-1/2 as (B, H, N, D) in the dtype of v. The N tokens are whole
    frames of ``tokens_per_frame`` tokens, each starting with its camera token."""
    from . import kernels

    B, H, N, D = q.shape
    if N % tokens_per_frame:
        raise ValueError(f"{N} tokens are not whole frames of {tokens_per_frame} tokens")
    order, num_candidates = _key_order(N, tokens_per_frame, q.device)
    percent = kernels.PERCENT * min(1.0, max(budget * N, MIN_KEYS) / num_candidates)
    out = []
    for b in range(B):  # the kernels take one sequence at a time
        qb, kb, vb = (t[b].to(torch.bfloat16).contiguous() for t in (q, k, v))
        kb, vb = kb.index_select(1, order), vb.index_select(1, order)
        generator = torch.Generator(device=q.device).manual_seed(seed)
        plan = kernels.make_plan(qb, kb, vb, percent, num_candidates, generator)
        out.append(kernels.attend(qb, kb, vb, plan, num_candidates, N).transpose(0, 1))
    return torch.stack(out).to(v.dtype)
