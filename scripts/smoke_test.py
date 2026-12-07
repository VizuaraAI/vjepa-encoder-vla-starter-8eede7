"""Offline smoke test: tiny random encoders and a synthetic LIBERO-format parquet file.

Runs in under a minute on CPU with no downloads. Checks that every encoder
plugs into the adapter and the tiny policy, that the V-JEPA masking code
produces valid predictor targets, and that the data loader reads the LeRobot
v3 parquet layout. Run it after every refactor:

    python scripts/smoke_test.py
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import Dinov2Config, Dinov2Model, SiglipConfig, SiglipModel, VJEPA2Config, VJEPA2Model

from vjepa_vla.data import CAMERAS, LiberoClips, episode_split
from vjepa_vla.encoders import ENCODERS, EncoderSpec, VisionEncoder
from vjepa_vla.finetune_vjepa import tube_masks
from vjepa_vla.train_tiny import TinyPolicy


def tiny_checkpoints(root: Path) -> dict[str, Path]:
    models = {
        "siglip": SiglipModel(SiglipConfig(
            vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                               num_attention_heads=4, image_size=64, patch_size=16),
            text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                             num_attention_heads=4, vocab_size=100))),
        "dinov2": Dinov2Model(Dinov2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                           intermediate_size=64, image_size=64, patch_size=16)),
        "vjepa2": VJEPA2Model(VJEPA2Config(crop_size=64, frames_per_clip=4, hidden_size=32, num_hidden_layers=2,
                                           num_attention_heads=4, pred_hidden_size=16, pred_num_hidden_layers=1,
                                           pred_num_attention_heads=4, pred_num_mask_tokens=10)),
    }
    paths = {}
    for name, model in models.items():
        paths[name] = root / name
        model.save_pretrained(paths[name])
        spec = ENCODERS[name]
        ENCODERS[name] = EncoderSpec(spec.name, str(paths[name]), 64, spec.mean, spec.std, spec.is_video)
    return paths


def synthetic_parquet(path: Path, episodes: int = 3, length: int = 12) -> None:
    def png() -> dict:
        buf = io.BytesIO()
        Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)).save(buf, format="PNG")
        return {"bytes": buf.getvalue(), "path": None}

    rows = [{CAMERAS[0]: png(), CAMERAS[1]: png(),
             "observation.state": np.random.randn(8).astype(np.float32).tolist(),
             "action": np.random.randn(7).astype(np.float32).tolist(),
             "episode_index": e, "frame_index": t, "task_index": e % 40}
            for e in range(episodes) for t in range(length)]
    pq.write_table(pa.Table.from_pylist(rows), path)


def main() -> None:
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        paths = tiny_checkpoints(tmp)
        synthetic_parquet(tmp / "file-000.parquet")
        ds = LiberoClips([tmp / "file-000.parquet"], num_frames=4, chunk=5)
        train_idx, val_idx = episode_split(ds, 0.34, seed=0)
        assert train_idx and val_idx
        item = ds[0]
        assert item["clip"].shape == (4, 3, 64, 64) and item["actions"].shape == (5, 7)
        batch = torch.utils.data.default_collate([ds[i] for i in range(4)])

        for name in ("siglip", "dinov2", "vjepa2"):
            enc = VisionEncoder(name, str(paths[name]))
            tokens = enc(batch["clip"])
            policy = TinyPolicy(enc, width=32, num_tokens=8, layers=1, heads=4, chunk=5)
            pred = policy(batch["clip"], batch["state"], batch["task_index"])
            loss = (pred - batch["actions"]).abs().mean()
            loss.backward()
            assert all(p.grad is None for p in enc.parameters()), "encoder must stay frozen"
            print(f"ok  {name:7s} tokens {tuple(tokens.shape)}  policy out {tuple(pred.shape)}  loss {loss.item():.3f}")

        vjepa = VJEPA2Model.from_pretrained(paths["vjepa2"])
        clip = torch.randn(2, 4, 3, 64, 64)
        grid = 64 // vjepa.config.patch_size
        ctx, tgt, _ = tube_masks(2, 4 // vjepa.config.tubelet_size, grid, num_blocks=2, block_frac=0.25,
                                 generator=torch.Generator().manual_seed(0))
        out = vjepa(pixel_values_videos=clip, context_mask=[ctx], target_mask=[tgt])
        assert out.predictor_output.last_hidden_state.shape[1] == tgt.shape[1]
        print(f"ok  vjepa2 masked prediction: {ctx.shape[1]} context / {tgt.shape[1]} target tokens")
    print("smoke test passed")


if __name__ == "__main__":
    main()
