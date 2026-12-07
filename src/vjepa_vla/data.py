"""LIBERO demonstrations straight from the Hugging Face Hub (no simulator needed).

Uses the LeRobot v3 export `HuggingFaceVLA/libero` (all four suites, 40 tasks,
two 256x256 cameras, 8-D state, 7-D action). Files are downloaded on demand,
so `max_files` controls how much disk you use (about 100 MB per file).
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from torch.utils.data import Dataset

REPO_ID = "HuggingFaceVLA/libero"
CAMERAS = ("observation.images.image", "observation.images.image2")


def download_files(repo_id: str = REPO_ID, max_files: int = 4, cache_dir: str | None = None) -> list[Path]:
    files = sorted(
        f for f in HfApi().list_repo_files(repo_id, repo_type="dataset")
        if f.startswith("data/") and f.endswith(".parquet")
    )
    files = files[:max_files] if max_files > 0 else files
    return [Path(hf_hub_download(repo_id, f, repo_type="dataset", cache_dir=cache_dir)) for f in files]


def decode(img: dict) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(img["bytes"])).convert("RGB"))


class LiberoClips(Dataset):
    """Returns short clips ending at frame t plus state, action chunk and task id.

    Item keys:
      clip:   (T, 3, H, W) float in [0, 1], frames t-T+1 .. t (clamped to episode start)
      state:  (8,) eef position (3), eef axis-angle (3), gripper qpos (2)
      future_state: (8,) state at t + horizon (clamped to episode end)
      actions: (chunk, 7) actions t .. t+chunk-1 (last action repeated at episode end)
      task_index, episode_index: ints
    """

    def __init__(self, files: list[Path], camera: str = CAMERAS[0], num_frames: int = 4,
                 chunk: int = 10, horizon: int = 5, frame_stride: int = 1):
        cols = [camera, "observation.state", "action", "episode_index", "frame_index", "task_index"]
        tables = [pq.read_table(f, columns=cols) for f in files]
        self.images = [img for t in tables for img in t.column(camera).to_pylist()]
        self.state = np.concatenate([np.stack(t.column("observation.state").to_pylist()) for t in tables]).astype(np.float32)
        self.action = np.concatenate([np.stack(t.column("action").to_pylist()) for t in tables]).astype(np.float32)
        self.episode = np.concatenate([t.column("episode_index").to_numpy() for t in tables])
        self.task = np.concatenate([t.column("task_index").to_numpy() for t in tables])
        self.num_frames, self.chunk, self.horizon = num_frames, chunk, horizon
        # First and last row index of each row's episode, for clamping.
        starts = np.r_[0, np.flatnonzero(np.diff(self.episode)) + 1]
        ends = np.r_[starts[1:], len(self.episode)] - 1
        ep_id = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(self.episode)]))
        self.ep_start, self.ep_end = starts[ep_id], ends[ep_id]
        self.indices = np.arange(0, len(self.episode), frame_stride)

    def __len__(self) -> int:
        return len(self.indices)

    def episodes(self) -> np.ndarray:
        return self.episode[self.indices]

    def __getitem__(self, i: int) -> dict:
        t = int(self.indices[i])
        s, e = self.ep_start[t], self.ep_end[t]
        frame_ids = np.clip(np.arange(t - self.num_frames + 1, t + 1), s, e)
        clip = np.stack([decode(self.images[j]) for j in frame_ids])
        act_ids = np.clip(np.arange(t, t + self.chunk), s, e)
        return {
            "clip": torch.from_numpy(clip).permute(0, 3, 1, 2).float() / 255.0,
            "state": torch.from_numpy(self.state[t]),
            "future_state": torch.from_numpy(self.state[min(t + self.horizon, e)]),
            "actions": torch.from_numpy(self.action[act_ids]),
            "task_index": int(self.task[t]),
            "episode_index": int(self.episode[t]),
        }


def episode_split(ds: LiberoClips, val_fraction: float = 0.2, seed: int = 0) -> tuple[list[int], list[int]]:
    """Split by episode so no episode leaks between train and validation."""
    eps = np.unique(ds.episodes())
    rng = np.random.default_rng(seed)
    val_eps = set(rng.choice(eps, size=max(1, int(len(eps) * val_fraction)), replace=False).tolist())
    ep_of_item = ds.episodes()
    train = [i for i in range(len(ds)) if ep_of_item[i] not in val_eps]
    val = [i for i in range(len(ds)) if ep_of_item[i] in val_eps]
    return train, val
