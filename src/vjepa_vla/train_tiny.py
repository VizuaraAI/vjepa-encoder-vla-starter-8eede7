"""Step 2: a small offline behavior-cloning policy with a swappable frozen encoder.

This is a fast sanity baseline that fits on a laptop GPU in under an hour. It
uses the same TokenAdapter as the SmolVLA swap, a task embedding in place of
language, a 4-layer transformer, and an action-chunk head trained with L1 loss.
It reports validation action error, NOT simulator success; use it to debug the
pipeline and to get an early encoder ranking before the SmolVLA runs.
"""

from __future__ import annotations

import json
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from .config import cli, device_from, run_dir
from .data import LiberoClips, download_files, episode_split
from .encoders import TokenAdapter, VisionEncoder

NUM_TASKS = 40  # HuggingFaceVLA/libero covers the 4 x 10 LIBERO tasks


class TinyPolicy(nn.Module):
    def __init__(self, encoder: VisionEncoder, width: int = 384, num_tokens: int = 64,
                 layers: int = 4, heads: int = 6, chunk: int = 10, action_dim: int = 7, state_dim: int = 8):
        super().__init__()
        self.encoder = encoder
        self.adapter = TokenAdapter(encoder.dim, width, num_tokens)
        self.task_emb = nn.Embedding(NUM_TASKS, width)
        self.state_proj = nn.Linear(state_dim, width)
        self.pos = nn.Parameter(torch.zeros(1, num_tokens + 2, width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.1, batch_first=True, norm_first=True)
        self.trunk = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, chunk * action_dim))
        self.chunk, self.action_dim = chunk, action_dim

    def forward(self, clip, state, task_index):
        with torch.no_grad():
            tokens = self.encoder(clip)
        x = torch.cat([self.adapter(tokens), self.task_emb(task_index)[:, None], self.state_proj(state)[:, None]], 1)
        x = self.trunk(x + self.pos)
        return self.head(x[:, -1]).view(-1, self.chunk, self.action_dim)


@torch.no_grad()
def evaluate(policy, loader, device) -> float:
    policy.eval()
    total, n = 0.0, 0
    for b in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = policy(b["clip"].to(device), b["state"].to(device), b["task_index"].to(device))
        total += (pred.float() - b["actions"].to(device)).abs().mean().item() * len(pred)
        n += len(pred)
    policy.train()
    return total / max(n, 1)


def main() -> None:
    cfg = cli("Train the tiny behavior-cloning baseline")
    device = device_from(cfg)
    d, t, e = cfg["data"], cfg["tiny_policy"], cfg["encoder"]
    files = download_files(d["repo_id"], d["max_files"])
    ds = LiberoClips(files, camera=d["camera"], num_frames=e["num_frames"], chunk=t["chunk"],
                     frame_stride=t["frame_stride"])
    train_idx, val_idx = episode_split(ds, d["val_fraction"], cfg["seed"])
    train_dl = DataLoader(Subset(ds, train_idx), batch_size=t["batch_size"], shuffle=True,
                          num_workers=d["num_workers"], drop_last=True)
    val_dl = DataLoader(Subset(ds, val_idx), batch_size=t["batch_size"], num_workers=d["num_workers"])

    encoder = VisionEncoder(e["name"], e.get("checkpoint"))
    policy = TinyPolicy(encoder, width=t["width"], num_tokens=e["num_tokens"], layers=t["layers"],
                        chunk=t["chunk"]).to(device)
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["steps"])

    tag = f"tiny_{e['name']}_{e.get('tag', 'base')}_f{e['num_frames']}_s{cfg['seed']}"
    out = run_dir(cfg, tag)
    print(f"[{tag}] trainable params: {sum(p.numel() for p in params) / 1e6:.2f}M, "
          f"train items {len(train_idx)}, val items {len(val_idx)}")

    step, start, log = 0, time.time(), []
    while step < t["steps"]:
        for b in train_dl:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = policy(b["clip"].to(device), b["state"].to(device), b["task_index"].to(device))
            loss = (pred.float() - b["actions"].to(device)).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % t["eval_every"] == 0 or step == t["steps"]:
                val = evaluate(policy, val_dl, device)
                log.append({"step": step, "train_l1": loss.item(), "val_l1": val, "minutes": (time.time() - start) / 60})
                print(json.dumps(log[-1]))
            if step >= t["steps"]:
                break

    torch.save({k: v for k, v in policy.state_dict().items() if not k.startswith("encoder.")}, out / "policy_head.pt")
    with open(out / "metrics.json", "w") as f:
        json.dump({"final_val_l1": log[-1]["val_l1"], "history": log}, f, indent=2)


if __name__ == "__main__":
    main()
