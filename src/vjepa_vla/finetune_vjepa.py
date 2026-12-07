"""Step 3: self-supervised fine-tuning of V-JEPA 2 on robot video (produces V-JEPA 2-FT).

Objective (JEPA-style masked latent prediction, no actions, no language):
  * sample spatial blocks and mask them through all frames ("tube" masking)
  * student encoder sees the clip with masked tubes blanked out in pixel space
    (so target content cannot leak through attention)
  * the V-JEPA 2 predictor regresses the features of the masked tokens
  * targets come from an EMA teacher that sees the clean clip; L1 loss on
    layer-normalized features

Only the last `train_last_blocks` encoder blocks and the predictor are updated,
which keeps memory inside a 16 GB GPU with bf16 and gradient checkpointing.
The result is saved with `save_pretrained`, so it can be loaded anywhere via
`encoder.name=vjepa2 encoder.checkpoint=<output_dir>/vjepa2_ft`.
"""

from __future__ import annotations

import copy
import json
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from transformers import AutoModel

from .config import cli, device_from, run_dir
from .data import LiberoClips, download_files, episode_split
from .encoders import ENCODERS


def tube_masks(batch: int, t_tokens: int, grid: int, num_blocks: int, block_frac: float,
               generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (context_idx, target_idx, spatial_mask) with a fixed number of targets per sample."""
    side = max(1, int(round(grid * block_frac ** 0.5)))
    masks = torch.zeros(batch, grid, grid, dtype=torch.bool)
    for b in range(batch):
        for _ in range(num_blocks):
            r, c = torch.randint(0, grid - side + 1, (2,), generator=generator).tolist()
            masks[b, r:r + side, c:c + side] = True
    # Equalize the number of masked patches across the batch (predictor needs rectangular index tensors).
    k = int(masks.flatten(1).sum(1).min())
    flat = torch.zeros(batch, grid * grid, dtype=torch.bool)
    for b in range(batch):
        idx = masks[b].flatten().nonzero().squeeze(1)
        flat[b, idx[torch.randperm(len(idx), generator=generator)[:k]]] = True
    full = flat.repeat(1, t_tokens)  # same spatial mask in every temporal slice
    order = torch.arange(full.shape[1])
    target = torch.stack([order[full[b]] for b in range(batch)])
    context = torch.stack([order[~full[b]] for b in range(batch)])
    return context, target, flat.view(batch, grid, grid)


def main() -> None:
    cfg = cli("Self-supervised fine-tuning of V-JEPA 2 on LIBERO video")
    device = device_from(cfg)
    d, ft = cfg["data"], cfg["vjepa_finetune"]
    spec = ENCODERS["vjepa2"]

    files = download_files(d["repo_id"], d["max_files"])
    ds = LiberoClips(files, camera=d["camera"], num_frames=ft["num_frames"], frame_stride=ft["frame_stride"])
    train_idx, _ = episode_split(ds, d["val_fraction"], cfg["seed"])
    loader = DataLoader(Subset(ds, train_idx), batch_size=ft["batch_size"], shuffle=True,
                        num_workers=d["num_workers"], drop_last=True)

    student = AutoModel.from_pretrained(spec.hf_id).to(device)
    teacher = copy.deepcopy(student).eval().requires_grad_(False)
    student.requires_grad_(False)
    blocks = student.encoder.layer
    for blk in list(blocks)[-ft["train_last_blocks"]:]:
        blk.requires_grad_(True)
    student.encoder.layernorm.requires_grad_(True)
    student.predictor.requires_grad_(True)
    if ft["gradient_checkpointing"] and hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable()
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=ft["lr"], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft["steps"])

    mean = torch.tensor(spec.mean, device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(spec.std, device=device).view(1, 1, 3, 1, 1)
    patch, tubelet, res = student.config.patch_size, student.config.tubelet_size, spec.resolution
    grid = res // patch
    gen = torch.Generator().manual_seed(cfg["seed"])
    out = run_dir(cfg, f"vjepa2_ft_s{cfg['seed']}")
    print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.1f}M")

    step, start, log = 0, time.time(), []
    student.train()
    while step < ft["steps"]:
        for batch in loader:
            clip = batch["clip"].to(device)
            b, t = clip.shape[:2]
            clip = F.interpolate(clip.flatten(0, 1), size=(res, res), mode="bilinear", antialias=True)
            clip = (clip.view(b, t, 3, res, res) - mean) / std
            ctx, tgt, spatial = tube_masks(b, t // tubelet, grid, ft["num_blocks"], ft["block_frac"], gen)
            pix_mask = spatial.to(device).repeat_interleave(patch, 1).repeat_interleave(patch, 2)
            masked = clip.masked_fill(pix_mask[:, None, None], 0.0)
            ctx, tgt = ctx.to(device), tgt.to(device)

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                with torch.no_grad():
                    target = teacher.get_vision_features(pixel_values_videos=clip)
                    target = F.layer_norm(target.float(), target.shape[-1:])
                    target = torch.gather(target, 1, tgt[..., None].expand(-1, -1, target.shape[-1]))
                pred = student(pixel_values_videos=masked, context_mask=[ctx], target_mask=[tgt])
                pred = pred.predictor_output.last_hidden_state
            loss = (pred.float() - target).abs().mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for ps, pt in zip(student.parameters(), teacher.parameters()):
                    pt.lerp_(ps, 1.0 - ft["ema"])
            step += 1
            if step % ft["log_every"] == 0 or step == ft["steps"]:
                log.append({"step": step, "loss": loss.item(), "minutes": (time.time() - start) / 60})
                print(json.dumps(log[-1]))
            if step >= ft["steps"]:
                break

    # The EMA teacher is the encoder we keep (standard JEPA practice).
    teacher.save_pretrained(out / "vjepa2_ft")
    with open(out / "metrics.json", "w") as f:
        json.dump(log, f, indent=2)
    print(f"saved fine-tuned encoder to {out / 'vjepa2_ft'}")


if __name__ == "__main__":
    main()
