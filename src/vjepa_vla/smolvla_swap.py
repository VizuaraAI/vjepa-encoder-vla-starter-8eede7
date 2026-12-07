"""Replace SmolVLA's vision tower with any encoder from `encoders.py`.

SmolVLA (LeRobot) embeds each camera image through
`policy.model.vlm_with_expert.embed_image(img)`, where `img` is (B, 3, H, W) in
[-1, 1] and the output is (B, N, D_text). We swap that method for
encoder -> TokenAdapter -> D_text. The adapter is registered as a submodule so
it is trained with the policy and saved in its state dict.

Encoder "native" leaves SmolVLA untouched (its own SigLIP + connector), which is
useful as a reference row; the controlled comparison uses the adapter path for
every encoder, including SigLIP.

Tested against lerobot==0.4.4 (see requirements.txt). If a later LeRobot
renames `embed_image`, `swap_encoder` raises a clear error instead of silently
training the wrong model.
"""

from __future__ import annotations

import types

import torch
import torch.nn as nn

from .encoders import TokenAdapter, VisionEncoder


class SwappedVision(nn.Module):
    def __init__(self, encoder: VisionEncoder, text_dim: int, num_tokens: int):
        super().__init__()
        self.encoder = encoder
        self.adapter = TokenAdapter(encoder.dim, text_dim, num_tokens)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        clip = ((img.float() + 1.0) / 2.0).clamp(0, 1)[:, None]  # (B, 1, 3, H, W) in [0, 1]
        with torch.set_grad_enabled(not self.encoder.frozen and torch.is_grad_enabled()):
            tokens = self.encoder(clip)
        return self.adapter(tokens)


def swap_encoder(policy, encoder_name: str, checkpoint: str | None = None,
                 num_tokens: int = 64, freeze: bool = True):
    """Patch a loaded SmolVLAPolicy in place and return the new vision module (or None for native)."""
    if encoder_name == "native":
        return None
    vlm_expert = getattr(getattr(policy, "model", None), "vlm_with_expert", None)
    if vlm_expert is None or not hasattr(vlm_expert, "embed_image"):
        raise RuntimeError("SmolVLA layout not recognised: expected policy.model.vlm_with_expert.embed_image. "
                           "Check the pinned lerobot version in requirements.txt.")
    text_dim = vlm_expert.get_vlm_model().text_model.get_input_embeddings().embedding_dim
    device = next(policy.parameters()).device
    vision = SwappedVision(VisionEncoder(encoder_name, checkpoint, freeze=freeze), text_dim, num_tokens).to(device)
    vlm_expert.swapped_vision = vision  # registers parameters on the policy

    def embed_image(self, image: torch.Tensor) -> torch.Tensor:
        out = self.swapped_vision(image)
        return out.to(self.get_vlm_model().text_model.get_input_embeddings().weight.dtype)

    vlm_expert.embed_image = types.MethodType(embed_image, vlm_expert)
    # The original SigLIP tower is no longer used; free its memory.
    vlm_model = vlm_expert.get_vlm_model()
    if hasattr(vlm_model, "vision_model"):
        vlm_model.vision_model = nn.Identity()
        torch.cuda.empty_cache()
    return vision


def trainable_state_dict(policy) -> dict[str, torch.Tensor]:
    """Everything that is trained (adapter, action expert, any unfrozen VLM layers)."""
    names = {n for n, p in policy.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in policy.state_dict().items() if k in names}
