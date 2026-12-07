#!/usr/bin/env bash
# Step 1: linear probes for every encoder (about 20 to 40 min per encoder on a 4090 laptop).
# Usage: bash scripts/run_probes.sh [extra --set overrides]
set -euo pipefail
for enc in siglip dinov2 vjepa2; do
  python -m vjepa_vla.run_probes --set encoder.name=$enc "$@"
done
# Temporal-context check for V-JEPA 2 (feeds the frames ablation)
for nf in 2 8; do
  python -m vjepa_vla.run_probes --set encoder.name=vjepa2 encoder.num_frames=$nf "$@"
done
