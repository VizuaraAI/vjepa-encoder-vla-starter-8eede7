"""Step 4: train SmolVLA on LIBERO with a swapped vision encoder (the main experiment).

Same data, steps, optimizer and schedule for every encoder; only `encoder.name`
(and `encoder.checkpoint` for V-JEPA 2-FT) changes between runs.

    python -m vjepa_vla.train_smolvla --set encoder.name=vjepa2 seed=1
"""

from __future__ import annotations

import json
import time

import torch
from torch.utils.data import DataLoader

from .config import cli, device_from, run_dir
from .smolvla_swap import swap_encoder, trainable_state_dict


def build_policy(cfg: dict, device: torch.device):
    """Builds SmolVLA from the pretrained base, sized to the LIBERO dataset, then swaps the encoder."""
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    s = cfg["smolvla"]
    meta = LeRobotDatasetMetadata(cfg["data"]["repo_id"])
    pcfg = SmolVLAConfig(device=str(device), chunk_size=s["chunk_size"], n_action_steps=s["n_action_steps"],
                         freeze_vision_encoder=True, train_expert_only=s["train_expert_only"])
    pcfg.pretrained_path = s["init_from"]
    policy = make_policy(pcfg, ds_meta=meta)
    swap_encoder(policy, cfg["encoder"]["name"], cfg["encoder"].get("checkpoint"), cfg["encoder"]["num_tokens"])
    pre, post = make_pre_post_processors(pcfg, dataset_stats=meta.stats)
    return policy, pre, post, meta


def main() -> None:
    cfg = cli("Train SmolVLA with a swappable encoder on LIBERO")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    device = device_from(cfg)
    s, e = cfg["smolvla"], cfg["encoder"]
    policy, pre, _, meta = build_policy(cfg, device)
    delta = {"action": [i / meta.fps for i in range(s["chunk_size"])]}
    episodes = list(range(s["max_episodes"])) if s.get("max_episodes") else None
    ds = LeRobotDataset(cfg["data"]["repo_id"], episodes=episodes, delta_timestamps=delta)
    loader = DataLoader(ds, batch_size=s["batch_size"], shuffle=True, num_workers=cfg["data"]["num_workers"],
                        drop_last=True, pin_memory=device.type == "cuda")

    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=s["lr"], betas=(0.9, 0.95), weight_decay=s["weight_decay"])
    warm = torch.optim.lr_scheduler.LinearLR(opt, 1e-3, 1.0, total_iters=s["warmup_steps"])
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s["steps"] - s["warmup_steps"])
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [warm, cos], milestones=[s["warmup_steps"]])

    tag = f"smolvla_{e['name']}_{e.get('tag', 'base')}_s{cfg['seed']}"
    out = run_dir(cfg, tag)
    n_train = sum(p.numel() for p in params)
    print(f"[{tag}] trainable params {n_train / 1e6:.1f}M, dataset frames {len(ds)}")

    policy.train()
    step, start, log = 0, time.time(), []
    while step < s["steps"]:
        for batch in loader:
            batch = pre(batch)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, _ = policy.forward(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, s["grad_clip"])
            opt.step()
            sched.step()
            step += 1
            if step % s["log_every"] == 0:
                log.append({"step": step, "loss": loss.item(), "lr": sched.get_last_lr()[0],
                            "minutes": (time.time() - start) / 60})
                print(json.dumps(log[-1]))
            if step % s["save_every"] == 0 or step == s["steps"]:
                torch.save(trainable_state_dict(policy), out / "trainable.pt")
            if step >= s["steps"]:
                break

    with open(out / "train_log.json", "w") as f:
        json.dump({"trainable_params": n_train, "history": log}, f, indent=2)
    print(f"saved {out / 'trainable.pt'}")


if __name__ == "__main__":
    main()
