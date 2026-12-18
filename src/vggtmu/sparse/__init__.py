"""Sparse global attention for long sequences, from ASAP-3R (Lu et al., 2026, https://asap3r.github.io).

Per head, k-means groups the queries, and each cluster attends to a water-filled sample of about ``budget`` x N keys
planned with its mean query, ratio-corrected so the softmax sums stay unbiased. Only the camera token of each frame is
always attended exactly. Training-free: the weights do not change. See ``VGGTMu.sparse_attention``.

Needs a CUDA GPU and Triton (shipped with the Linux CUDA builds of PyTorch).
"""

from .attention import SparseAttention, sparse_attention

__all__ = ["SparseAttention", "sparse_attention"]
