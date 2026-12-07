"""Step 1 of the project: linear probes on frozen encoder features.

Predicts task-relevant variables from mean-pooled encoder features:
  - eef_pos      end-effector position (3-D)      ridge regression, R^2
  - gripper      gripper opening (2-D)            ridge regression, R^2
  - delta_eef    eef motion over the next k steps  ridge regression, R^2 (dynamics)
  - task         which of the 40 LIBERO tasks       logistic regression, accuracy

The ranking of encoders here is a cheap prediction of which one should help the policy.
"""

from __future__ import annotations

import json

import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset

from .config import cli, device_from, run_dir
from .data import LiberoClips, download_files, episode_split
from .encoders import VisionEncoder, pooled_features


def extract(encoder: VisionEncoder, ds, indices, device, batch_size: int, workers: int):
    loader = DataLoader(Subset(ds, indices), batch_size=batch_size, num_workers=workers)
    feats, state, future, task = [], [], [], []
    for batch in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            feats.append(pooled_features(encoder, batch["clip"].to(device)).cpu())
        state.append(batch["state"])
        future.append(batch["future_state"])
        task.append(batch["task_index"])
    return (torch.cat(feats).numpy(), torch.cat(state).numpy(),
            torch.cat(future).numpy(), torch.cat(task).numpy())


def probe(cfg: dict) -> dict:
    device = device_from(cfg)
    d, p = cfg["data"], cfg["probe"]
    files = download_files(d["repo_id"], d["max_files"])
    ds = LiberoClips(files, camera=d["camera"], num_frames=cfg["encoder"]["num_frames"],
                     horizon=p["horizon"], frame_stride=p["frame_stride"])
    train_idx, val_idx = episode_split(ds, d["val_fraction"], cfg["seed"])
    encoder = VisionEncoder(cfg["encoder"]["name"], cfg["encoder"].get("checkpoint")).to(device)

    xtr, str_, ftr, ttr = extract(encoder, ds, train_idx, device, p["batch_size"], d["num_workers"])
    xva, sva, fva, tva = extract(encoder, ds, val_idx, device, p["batch_size"], d["num_workers"])
    scaler = StandardScaler().fit(xtr)
    xtr, xva = scaler.transform(xtr), scaler.transform(xva)

    targets = {
        "eef_pos": (str_[:, :3], sva[:, :3]),
        "gripper": (str_[:, 6:8], sva[:, 6:8]),
        "delta_eef": (ftr[:, :3] - str_[:, :3], fva[:, :3] - sva[:, :3]),
    }
    results = {}
    for name, (ytr, yva) in targets.items():
        model = Ridge(alpha=p["ridge_alpha"]).fit(xtr, ytr)
        results[f"{name}_r2"] = float(r2_score(yva, model.predict(xva)))
    clf = LogisticRegression(max_iter=2000).fit(xtr, ttr)
    results["task_acc"] = float(accuracy_score(tva, clf.predict(xva)))
    results["n_train"], results["n_val"] = len(train_idx), len(val_idx)
    return results


def main() -> None:
    cfg = cli("Linear probes on frozen encoder features")
    tag = f"probe_{cfg['encoder']['name']}_{cfg['encoder'].get('tag', 'base')}_f{cfg['encoder']['num_frames']}_s{cfg['seed']}"
    out = run_dir(cfg, tag)
    results = probe(cfg)
    print(json.dumps(results, indent=2))
    with open(out / "probe_results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
