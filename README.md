# vjepa-encoder-vla-starter

**Does a fine-tuned V-JEPA make a better encoder for a robot policy?**

Herick, this is the starter code for your RL-CV problem 7 (encoders) project and
the Build JEPA from Scratch research kit. One policy (SmolVLA), one dataset
(LIBERO), one training budget, four vision encoders:

| Encoder | What it is | Config |
|---|---|---|
| SigLIP | image-text contrastive, SmolVLA's default family | `encoder.name=siglip` |
| DINOv2 ViT-L/14 | image self-supervised | `encoder.name=dinov2` |
| V-JEPA 2 ViT-L (frozen) | video joint-embedding predictive pretraining | `encoder.name=vjepa2` |
| V-JEPA 2-FT | V-JEPA 2 after self-supervised fine-tuning on LIBERO video | `encoder.name=vjepa2 encoder.tag=ft encoder.checkpoint=<path>` |

The research question: at matched policy size and budget, does V-JEPA 2
(frozen or fine-tuned on robot video) raise LIBERO success over SigLIP and
DINOv2, and on which suites (Spatial, Object, Goal, Long)?

## Setup

Laptop (RTX 4090 laptop GPU, 16 GB) or Colab Pro+. Python 3.10 to 3.12.

```bash
git clone <this repo> && cd vjepa-encoder-vla-starter
python -m venv .venv && source .venv/bin/activate
bash scripts/setup.sh          # installs requirements, the package, runs the smoke test
huggingface-cli login          # needed once for model and dataset downloads
```

On Colab: `!pip install -r requirements.txt && pip install -e .` then run the
same `python -m ...` commands in cells. Keep `runs/` on Google Drive so
checkpoints survive disconnects (`--set output_dir=/content/drive/MyDrive/vjepa_runs`).

The smoke test (`python scripts/smoke_test.py`) needs no downloads and no GPU.
It builds tiny random versions of all three encoder families and checks the
whole pipeline. Run it after every change.

## The pipeline, in order

| Step | Command | Where | Time (rough) | Feeds |
|---|---|---|---|---|
| 0 | `python scripts/smoke_test.py` | anywhere | 1 min | sanity |
| 1 | `bash scripts/run_probes.sh` | laptop | 20 to 40 min per encoder | Fig. 2b, Sec. 3.3 |
| 2 | `bash scripts/run_tiny.sh` | laptop | 30 to 60 min per run | early ranking |
| 3 | `bash scripts/finetune_vjepa.sh` | Colab A100 | a few hours | V-JEPA 2-FT |
| 4 | `bash scripts/train_smolvla.sh` | Vizuara GPUs (quick checks on laptop) | hours per run | Table 1 |
| 5 | `bash scripts/eval_libero.sh vjepa2 base 0` | laptop or Colab | about 1 h per suite | Table 1 |
| 6 | `python scripts/aggregate_results.py runs` | anywhere | seconds | Table 1 |

Every entry point reads `configs/default.yaml`; override anything with
`--set key=value`, for example:

```bash
python -m vjepa_vla.run_probes --set encoder.name=dinov2 data.max_files=8
python -m vjepa_vla.train_smolvla --set encoder.name=vjepa2 smolvla.steps=2000 smolvla.max_episodes=100 smolvla.batch_size=8
```

## Layout

```
configs/default.yaml        all hyperparameters (one file, dotted overrides)
src/vjepa_vla/
  encoders.py               SigLIP / DINOv2 / V-JEPA 2 behind one interface + TokenAdapter
  data.py                   LIBERO demos from the HF Hub (HuggingFaceVLA/libero), clips + action chunks
  run_probes.py             step 1: linear probes (eef position, gripper, motion, task id)
  train_tiny.py             step 2: small offline behavior-cloning policy, swappable encoder
  finetune_vjepa.py         step 3: JEPA masked latent prediction on robot video -> V-JEPA 2-FT
  smolvla_swap.py           replaces SmolVLA's vision tower with any encoder + adapter
  train_smolvla.py          step 4: matched-budget SmolVLA training
  eval_libero.py            step 5: LIBERO simulator success per suite
scripts/                    shell wrappers, smoke test, results aggregation
experiments/log_template.md one row per run, mapped to the paper's tables
```

## Notes and known limits

- Data: `HuggingFaceVLA/libero` holds all four suites (40 tasks, about 1,700
  episodes, about 37 GB). `data.max_files` limits the download for steps 1 to 3
  (each file is about 100 MB, about 5 episodes).
- LeRobot is pinned to 0.4.4 because `smolvla_swap.py` patches
  `policy.model.vlm_with_expert.embed_image`. If you upgrade LeRobot, re-check
  that method and rerun the smoke test plus a 200-step SmolVLA run.
- For fairness, every encoder (including SigLIP) goes through the same
  `TokenAdapter` (64 tokens per camera). `encoder.name=native` trains SmolVLA
  untouched, which is a useful reference row but not part of the controlled comparison.
- Headless LIBERO rendering needs `MUJOCO_GL=egl`.
- Closest prior work to read before writing: JEPA-VLA (arXiv 2602.11832),
  SaiVLA-JEPA (2610.38508), V-JEPA Policy (2609.37250), JEPA-WAM (2608.09381).
