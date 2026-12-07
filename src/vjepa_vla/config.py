"""Tiny config helper: YAML file plus dotted command-line overrides.

Example:
    python -m vjepa_vla.run_probes --config configs/default.yaml --set encoder.name=dinov2 data.max_files=8
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def _parse_value(raw: str) -> Any:
    return yaml.safe_load(raw)


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = _parse_value(raw)
    return cfg


def cli(description: str) -> dict:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. encoder.name=vjepa2")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    seed_everything(cfg.get("seed", 0))
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device_from(cfg: dict) -> torch.device:
    want = cfg.get("device", "auto")
    if want == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(want)


def run_dir(cfg: dict, tag: str) -> Path:
    out = Path(cfg.get("output_dir", "runs")) / tag
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out
