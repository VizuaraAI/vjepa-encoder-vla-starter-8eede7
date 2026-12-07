"""Step 5: LIBERO success rate per suite for a trained encoder-swapped SmolVLA.

    python -m vjepa_vla.eval_libero --set encoder.name=vjepa2 eval.checkpoint=runs/smolvla_vjepa2_base_s0/trainable.pt

Writes eval_<suite>.json files whose numbers go straight into experiments/log.md
and Table 1 of the paper. Requires the LIBERO simulator (`pip install -e ".[libero]"`
style extra, see README) and MuJoCo rendering (set MUJOCO_GL=egl on headless GPUs).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .config import cli, device_from, run_dir
from .train_smolvla import build_policy


def main() -> None:
    cfg = cli("Evaluate an encoder-swapped SmolVLA in the LIBERO simulator")
    from lerobot.envs.configs import LiberoEnv
    from lerobot.envs.factory import make_env, make_env_pre_post_processors
    from lerobot.envs.utils import close_envs
    from lerobot.scripts.lerobot_eval import eval_policy_all

    device = device_from(cfg)
    ev, e = cfg["eval"], cfg["encoder"]
    policy, pre, post, _ = build_policy(cfg, device)
    state = torch.load(ev["checkpoint"], map_location="cpu")
    missing, unexpected = policy.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"Checkpoint has keys the policy does not: {unexpected[:5]}")
    policy.eval()

    out = run_dir(cfg, f"eval_{e['name']}_{e.get('tag', 'base')}_s{cfg['seed']}")
    summary = {}
    for suite in ev["suites"]:
        env_cfg = LiberoEnv(task=suite, camera_name_mapping=ev.get("camera_name_mapping"))
        envs = make_env(env_cfg, n_envs=ev["batch_size"])
        env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy.config)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            info = eval_policy_all(envs=envs, policy=policy, env_preprocessor=env_pre, env_postprocessor=env_post,
                                   preprocessor=pre, postprocessor=post, n_episodes=ev["n_episodes"],
                                   max_episodes_rendered=ev["videos"], videos_dir=Path(out) / "videos" / suite,
                                   start_seed=cfg["seed"])
        close_envs(envs)
        with open(out / f"eval_{suite}.json", "w") as f:
            json.dump(info, f, indent=2, default=str)
        summary[suite] = info.get("overall", info)
        print(suite, json.dumps(summary[suite], default=str))
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)


if __name__ == "__main__":
    main()
