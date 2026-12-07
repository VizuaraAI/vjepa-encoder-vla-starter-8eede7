#!/usr/bin/env bash
# Step 5: LIBERO success per suite for one trained run.
# Usage: bash scripts/eval_libero.sh <encoder> <tag> <seed> [checkpoint_path_of_finetuned_encoder]
set -euo pipefail
ENC=$1; TAG=$2; SEED=$3; CKPT=${4:-null}
export MUJOCO_GL=${MUJOCO_GL:-egl}
python -m vjepa_vla.eval_libero --set encoder.name=$ENC encoder.tag=$TAG encoder.checkpoint=$CKPT seed=$SEED \
  eval.checkpoint=runs/smolvla_${ENC}_${TAG}_s${SEED}/trainable.pt
