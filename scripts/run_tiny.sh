#!/usr/bin/env bash
# Step 2: tiny offline behavior-cloning baseline, 3 seeds x 3 encoders.
set -euo pipefail
for seed in 0 1 2; do
  for enc in siglip dinov2 vjepa2; do
    python -m vjepa_vla.train_tiny --set encoder.name=$enc seed=$seed "$@"
  done
done
