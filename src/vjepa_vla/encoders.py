"""Swappable vision encoders behind one interface.

Every encoder maps a batch of RGB clips in [0, 1] with shape (B, T, 3, H, W)
to a token sequence (B, N, D). Image encoders use only the last frame; V-JEPA 2
consumes the whole clip (T is padded to a multiple of its tubelet size).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    hf_id: str
    resolution: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    is_video: bool


ENCODERS: dict[str, EncoderSpec] = {
    "siglip": EncoderSpec("siglip", "google/siglip-large-patch16-256", 256, SIGLIP_MEAN, SIGLIP_STD, False),
    "dinov2": EncoderSpec("dinov2", "facebook/dinov2-large", 224, IMAGENET_MEAN, IMAGENET_STD, False),
    "vjepa2": EncoderSpec("vjepa2", "facebook/vjepa2-vitl-fpc64-256", 256, IMAGENET_MEAN, IMAGENET_STD, True),
}


class VisionEncoder(nn.Module):
    """Wraps a Hugging Face backbone and returns patch tokens."""

    def __init__(self, name: str, checkpoint: str | None = None, freeze: bool = True):
        super().__init__()
        if name not in ENCODERS:
            raise ValueError(f"Unknown encoder '{name}'. Choose from {sorted(ENCODERS)}.")
        self.spec = ENCODERS[name]
        model = AutoModel.from_pretrained(checkpoint or self.spec.hf_id)
        # SigLIP checkpoints contain a text tower we do not need.
        self.backbone = model.vision_model if hasattr(model, "vision_model") else model
        self.tubelet = getattr(model.config, "tubelet_size", 1)
        self.register_buffer("mean", torch.tensor(self.spec.mean).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(self.spec.std).view(1, 1, 3, 1, 1), persistent=False)
        self.frozen = freeze
        if freeze:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

    @property
    def dim(self) -> int:
        cfg = self.backbone.config
        return getattr(cfg, "hidden_size", None) or cfg.vision_config.hidden_size

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def preprocess(self, clip: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = clip.shape
        r = self.spec.resolution
        x = clip.reshape(b * t, c, h, w)
        if (h, w) != (r, r):
            x = F.interpolate(x, size=(r, r), mode="bilinear", align_corners=False, antialias=True)
        x = x.reshape(b, t, c, r, r)
        return (x - self.mean) / self.std

    def forward(self, clip: torch.Tensor) -> torch.Tensor:
        """clip: (B, T, 3, H, W) in [0, 1]. Returns (B, N, D)."""
        x = self.preprocess(clip)
        dtype = next(self.backbone.parameters()).dtype
        if self.spec.is_video:
            t = x.shape[1]
            pad = (-t) % self.tubelet
            if pad:
                x = torch.cat([x[:, :1].expand(-1, pad, -1, -1, -1), x], dim=1)
            return self.backbone.get_vision_features(pixel_values_videos=x.to(dtype))
        out = self.backbone(pixel_values=x[:, -1].to(dtype))
        tokens = out.last_hidden_state
        if self.spec.name == "dinov2":
            tokens = tokens[:, 1:]  # drop CLS, keep patch tokens
        return tokens


class TokenAdapter(nn.Module):
    """Pools encoder tokens to a fixed budget and projects them to a target width.

    Every encoder goes through the same adapter so the downstream policy sees
    identically shaped inputs; this is what makes the comparison controlled.
    """

    def __init__(self, in_dim: int, out_dim: int, num_tokens: int = 64):
        super().__init__()
        self.num_tokens = num_tokens
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Sequential(nn.Linear(in_dim, out_dim), nn.GELU(), nn.Linear(out_dim, out_dim))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.norm(tokens.float())
        x = F.adaptive_avg_pool1d(x.transpose(1, 2), self.num_tokens).transpose(1, 2)
        return self.proj(x)


def pooled_features(encoder: VisionEncoder, clip: torch.Tensor) -> torch.Tensor:
    """Mean-pooled feature vector per clip, used by the linear probes."""
    with torch.no_grad():
        return encoder(clip).float().mean(dim=1)
