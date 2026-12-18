from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .conditioning import Conditioning, PoseConditioner, fix_known_edges
from .dinov3 import DINOv3
from .geometry import encoding_to_camera
from .heads import CameraHead, RelCameraHead, ScaleHead
from .layers import GatedBlock, RopeEmbedding
from .solver import Solver, solve
from .sparse import SparseAttention
from .sparse.attention import SEED

WEIGHTS_URL = "https://github.com/davnords/storage/releases/download/vggtmu-v1.0/vggtmu.pt"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


@torch.compiler.assume_constant_result
def _amp_dtype() -> torch.dtype:
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


@torch.compiler.assume_constant_result
def _loop_times(steps: int) -> list[float]:
    return torch.linspace(0, 1, steps).tolist() + [1.0]


@dataclass
class ReferenceCache:
    """A block of frames run once, for single frames to attend to (``VGGTMu.query``)."""

    kv: list = field(default_factory=list)  # keys and values of the global attention, per loop step
    head_kv: list = field(default_factory=list)  # and of the camera head blocks
    pose_enc: torch.Tensor | None = None  # (1, R, 9)
    feat: torch.Tensor | None = None  # (1, R, 2C) camera features
    tokens: torch.Tensor | None = None  # (1, R, P, C) encoder tokens


@dataclass(frozen=True)
class VGGTMuConfig:
    dim: int = 384
    num_heads: int = 6
    num_register_tokens: int = 16
    steps: int = 12  # loop steps at inference
    train_steps: tuple[int, int] = (8, 16)  # range of the loop steps sampled in training
    num_feature_layers: int = 4  # trunk features matched to the teacher's, at evenly spaced loop steps
    teacher_dim: int = 1024


class VGGTMu(nn.Module):
    """A DINOv3 encoder followed by one frame-attention and one global-attention block, looped
    ``steps`` times, and heads for the relative poses, their uncertainty and the metric scale."""

    def __init__(self, cfg: VGGTMuConfig = VGGTMuConfig(), encoder: DINOv3 | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        dim = cfg.dim
        self.encoder = encoder or DINOv3()
        self.encoder_proj = nn.Linear(self.encoder.embed_dim, dim)
        self.camera_token = nn.Parameter(torch.randn(1, 2, 1, dim) * 1e-3)
        self.register_token = nn.Parameter(torch.randn(1, 2, cfg.num_register_tokens, dim) * 1e-3)
        self.rope = RopeEmbedding(dim, cfg.num_heads)
        self.frame_block = GatedBlock(dim, cfg.num_heads)
        self.global_block = GatedBlock(dim, cfg.num_heads)
        self.conditioner = PoseConditioner(dim)
        self.camera_head = CameraHead(2 * dim)
        self.rel_head = RelCameraHead(2 * dim)
        self.scale_head = ScaleHead(2 * dim)
        self.feature_projectors = None  # set by the trainer
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 1, 3, 1, 1), persistent=False)
        # Sparse global attention (ASAP-3R) for inputs of 1,000 frames or more on a GPU. None: always dense.
        self.sparse_attention: SparseAttention | None = SparseAttention()

    @classmethod
    def from_pretrained(cls, weights: str | None = None) -> "VGGTMu":
        """The released weights, or a local file of weights (e.g. ``runs/<name>/vggtmu.pt`` from ``train.py``)."""
        model = cls()
        if weights is None:
            state = torch.hub.load_state_dict_from_url(WEIGHTS_URL, map_location="cpu", file_name="vggtmu-v1.0.pt")
        else:
            state = torch.load(weights, map_location="cpu")
        model.load_state_dict(state)
        return model.eval()

    @property
    def num_special(self) -> int:
        return 1 + self.cfg.num_register_tokens

    def encode(self, images: torch.Tensor, cls: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """(B, N, 3, H, W) images -> (B, N, P, C) encoder tokens, and with ``cls`` the (B, N, 768) DINOv3 class tokens."""
        B, N = images.shape[:2]
        out = self.encoder(((images - self.mean) / self.std).flatten(0, 1), cls=cls)
        x = self.encoder_proj(out[0] if cls else out).unflatten(0, (B, N))
        return (x, out[1].unflatten(0, (B, N))) if cls else x

    def trunk(
        self, images: torch.Tensor, cond_embed: torch.Tensor, steps: int, tokens: torch.Tensor | None = None, kv: list | None = None
    ) -> list[torch.Tensor]:
        """(B, N, 3, H, W) images -> [frame, global] features (B, N, P, 2C) at evenly spaced loop steps, the last one last.

        ``tokens``: the encoder tokens if already computed. The keys and values of the global attention at each step
        are appended to ``kv`` if given.
        """
        B, N, _, H, W = images.shape
        x = (self.encode(images) if tokens is None else tokens).flatten(0, 1)
        special = torch.cat([self.camera_token, self.register_token], dim=2)  # first frame, other frames
        special = torch.cat([special[:, :1], special[:, 1:].expand(-1, N - 1, -1, -1)], dim=1).expand(B, -1, -1, -1)
        x = torch.cat([special.flatten(0, 1), x], dim=1) + cond_embed.flatten(0, 1)[:, None]
        P, C = x.shape[1:]
        rope = self.rope(H // 16, W // 16)
        ts = torch.linspace(0, 1, steps).tolist() + [1.0]
        n = self.cfg.num_feature_layers
        keep = [round((j + 1) / n * (steps - 1)) for j in range(n)]
        sparse = self.sparse_attention
        sparse = sparse if sparse is not None and not self.training and sparse.applies(images) else None
        feats = {}
        try:
            for i in range(steps):
                t = x.new_tensor([[ts[i], ts[i + 1]]])
                frame = self.frame_block(x, t, rope)
                g = frame.reshape(B, N * P, C)
                if kv is not None:
                    kv.append(self.global_block.kv(g))
                self.global_block.attn.sparse = (P, sparse.budget, SEED + i) if sparse is not None else None
                x = self.global_block(g, t).reshape(B * N, P, C)
                if i in keep:
                    feats[i] = torch.cat([frame, x], dim=-1).reshape(B, N, P, 2 * C)
        finally:
            self.global_block.attn.sparse = None
        return [feats[i] for i in keep]

    def forward(
        self,
        images: torch.Tensor,
        cond: Conditioning | None = None,
        steps: int | None = None,
        tokens: torch.Tensor | None = None,
        cache: ReferenceCache | None = None,
    ) -> dict:
        """``images`` (B, N, 3, H, W) in [0, 1] with H and W multiples of 16.

        Returns the relative poses ``rel_pose_enc`` (B, N, N, 9), their confidence logits ``rel_conf`` and
        information parameters ``rel_l_params``, the per-frame head's ``pose_enc`` (B, N, 9), the metric
        scale ``log_scale`` (B,) of the trajectory, and in training the trunk features ``feats``.
        ``tokens``: precomputed encoder tokens (``encode``). ``cache``: filled for ``query``.
        """
        if images.dim() == 4:
            images = images[None]
        B, N = images.shape[:2]
        cond_embed = self.conditioner((cond or Conditioning.empty(B, N)).to(images.device))
        kv = cache.kv if cache is not None else None
        with self._autocast(images):
            if cache is not None and tokens is None:
                tokens = self.encode(images)
            feats = self.trunk(images, cond_embed, steps or self.cfg.steps, tokens, kv)
        with torch.autocast(images.device.type, enabled=False):
            pose_enc, feat = self.camera_head(feats[-1], self.num_special, cache.head_kv if cache is not None else None)
            out = {"pose_enc": pose_enc, **self.rel_head(feat, pose_enc), "log_scale": self.scale_head(feat)}
            if self.feature_projectors is not None and self.training:
                out["feats"] = [proj(f.float()) for proj, f in zip(self.feature_projectors, feats)]
        if cache is not None:
            cache.pose_enc, cache.feat, cache.tokens = pose_enc, feat, tokens
        return out

    def query(self, image: torch.Tensor, cache: ReferenceCache) -> dict[str, torch.Tensor]:
        """One (1, 3, H, W) frame against a block of frames run with ``cache``, which is left unchanged.

        Returns its relative poses ``rel_pose_enc`` (1, R, 9) to the R cached frames, with ``rel_conf`` and
        ``rel_l_params``, and its encoder ``tokens`` (1, 1, P, C) and DINOv3 class token ``cls`` (1, 1, 768).
        """
        images = image[None]
        _, _, _, H, W = images.shape
        with self._autocast(images):
            tokens, cls = self.encode(images, cls=True)
            special = torch.cat([self.camera_token, self.register_token], dim=2)[:, 1:]
            x = torch.cat([special.flatten(0, 1), tokens.flatten(0, 1)], dim=1)
            P, C = x.shape[1:]
            rope = self.rope(H // 16, W // 16)
            steps = self.cfg.steps
            ts = _loop_times(steps)
            for i in range(steps):
                t = x.new_tensor([[ts[i], ts[i + 1]]])
                frame = self.frame_block(x, t, rope)
                x = self.global_block.query(frame, t, cache.kv[i])
            final = torch.cat([frame, x], dim=-1).reshape(1, 1, P, 2 * C)
        with torch.autocast(images.device.type, enabled=False):
            _, feat = self.camera_head.query(final, self.num_special, cache.head_kv)
            out = self.rel_head.query(feat, cache.feat, cache.pose_enc)
        return {**out, "tokens": tokens, "cls": cls}

    @staticmethod
    def _autocast(images: torch.Tensor) -> torch.autocast:
        return torch.autocast(images.device.type, dtype=_amp_dtype(), enabled=images.device.type == "cuda")

    @torch.no_grad()
    def predict(
        self, images: torch.Tensor, cond: Conditioning | None = None, solver: Solver = "averaging"
    ) -> dict[str, torch.Tensor]:
        """Absolute cameras for (N, 3, H, W) or (B, N, 3, H, W) images, with the first camera at the identity.

        ``extrinsics`` (B, N, 3, 4) camera-from-world, in metres via ``scale``; ``intrinsics`` (B, N, 3, 3);
        ``confidence`` (B, N, N) of the relative poses. With known poses in ``cond``, the extrinsics are in
        the frame and unit of the given poses (see ``Conditioning.to_input_frame``).
        """
        out = self(images, cond)
        rel = fix_known_edges(out, cond.to(images.device)) if cond is not None and cond.pose_mask.any() else out
        enc = solve(rel, solver)
        extrinsics, intrinsics = encoding_to_camera(enc, images.shape[-2:])
        scale = out["log_scale"].exp()
        return {"extrinsics": extrinsics, "intrinsics": intrinsics, "scale": scale, "confidence": torch.sigmoid(out["rel_conf"])}
