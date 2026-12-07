#!/usr/bin/env bash
# Step 3: produce V-JEPA 2-FT. Multi-hour: run on Colab Pro+ (A100) rather than the laptop.
# On 16 GB, if you run out of memory use: --set vjepa_finetune.num_frames=8 vjepa_finetune.batch_size=2
set -euo pipefail
python -m vjepa_vla.finetune_vjepa --set data.max_files=40 "$@"
# Then probe the fine-tuned encoder:
python -m vjepa_vla.run_probes --set encoder.name=vjepa2 encoder.tag=ft encoder.checkpoint=runs/vjepa2_ft_s0/vjepa2_ft
