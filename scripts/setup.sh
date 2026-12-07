#!/usr/bin/env bash
# One-time environment setup (laptop or Colab). Usage: bash scripts/setup.sh
set -euo pipefail
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
# Headless MuJoCo rendering for the LIBERO simulator
echo 'export MUJOCO_GL=egl' >> ~/.bashrc || true
python scripts/smoke_test.py
