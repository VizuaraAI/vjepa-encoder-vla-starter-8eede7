#!/usr/bin/env bash
# Step 4: main experiment. Same budget for every encoder, 3 seeds.
# Large runs go to Vizuara GPUs; for a quick laptop check add: smolvla.steps=2000 smolvla.max_episodes=100 smolvla.batch_size=8
set -euo pipefail
FT=${FT:-runs/vjepa2_ft_s0/vjepa2_ft}
for seed in ${SEEDS:-0 1 2}; do
  python -m vjepa_vla.train_smolvla --set encoder.name=siglip seed=$seed "$@"
  python -m vjepa_vla.train_smolvla --set encoder.name=dinov2 seed=$seed "$@"
  python -m vjepa_vla.train_smolvla --set encoder.name=vjepa2 seed=$seed "$@"
  python -m vjepa_vla.train_smolvla --set encoder.name=vjepa2 encoder.tag=ft encoder.checkpoint=$FT seed=$seed "$@"
done
