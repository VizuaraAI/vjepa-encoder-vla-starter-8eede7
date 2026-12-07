# CLAUDE.md

Instructions for the coding agent working in this repository with Herick Asmani.

## Project goal

A workshop paper (target: an ICLR 2027 workshop, submissions around 1 Feb 2027)
answering one question with a controlled experiment:

> Does a V-JEPA 2 encoder, frozen or fine-tuned on robot video, give a SmolVLA
> policy a higher LIBERO success rate than SigLIP or DINOv2 at matched policy
> size and training budget, and on which suites (Spatial, Object, Goal, Long)?

The only variable is the vision encoder. Data, steps, optimizer, schedule,
token budget (64 per camera via `TokenAdapter`) and policy size must stay
identical across encoders. Any change that breaks this is a bug, even if it
improves one number.

## Who you are working with

Herick has six years of applied self-supervised vision experience (retrieval,
detection, multimodal) and is newer to robot learning, VLAs and LIBERO. Explain
robotics-specific details (action chunks, LIBERO suites, MuJoCo rendering,
LeRobot processors) when they come up. Skip explanations of standard deep
learning.

Compute: RTX 4090 laptop GPU (16 GB) for probes, small fine-tunes and LIBERO
evaluation; Colab Pro+ for multi-hour jobs (laptop thermals); Vizuara GPUs run
the large SmolVLA trainings. About 25 to 30 hours per week.

## Layout

- `configs/default.yaml`: single source of hyperparameters. New knobs go here, not as hard-coded constants.
- `src/vjepa_vla/encoders.py`: `ENCODERS` registry, `VisionEncoder` (clip `(B,T,3,H,W)` in [0,1] to tokens `(B,N,D)`), `TokenAdapter`.
- `src/vjepa_vla/data.py`: `LiberoClips` over the HF Hub parquet files of `HuggingFaceVLA/libero`; always split by episode (`episode_split`).
- `src/vjepa_vla/run_probes.py`, `train_tiny.py`, `finetune_vjepa.py`: steps 1 to 3, no LeRobot dependency.
- `src/vjepa_vla/smolvla_swap.py`, `train_smolvla.py`, `eval_libero.py`: steps 4 and 5, depend on `lerobot==0.4.4`.
- `scripts/`: shell wrappers, `smoke_test.py`, `aggregate_results.py`.
- `experiments/log_template.md`: copy to `experiments/log.md`; each row maps to a paper table cell.

## Conventions

- Run `python scripts/smoke_test.py` after every code change. It must pass on CPU with no downloads. Extend it when you add a module.
- Every run writes to `runs/<stage>_<encoder>_<tag>_s<seed>/` with the resolved `config.yaml`. Do not overwrite runs; bump the seed or tag.
- Report results with at least 3 seeds and 95% confidence intervals. Never report a single-seed number as a finding.
- Encoders are frozen during policy training unless a config flag explicitly says otherwise (that is an ablation).
- Keep the code small and readable: plain PyTorch, no new frameworks. Type hints, docstrings for public functions, no dead code.
- bf16 autocast on CUDA; keep memory inside 16 GB for anything meant to run on the laptop.
- Do not commit data, checkpoints or `runs/` (see `.gitignore`).
- When a result surprises you, add a dated line to section F of `experiments/log.md`.
- In writing (paper, README, commit messages) do not use em dashes.

## Next steps (in order)

1. Prior-work check: read JEPA-VLA (arXiv 2602.11832) closely and note its base VLA, whether V-JEPA 2 is frozen, and its LIBERO numbers; skim SaiVLA-JEPA (2610.38508), V-JEPA Policy (2609.37250), JEPA-WAM (2608.09381), VLA-JEPA (2602.10098). Write a half-page "what we add" note in `experiments/log.md`.
2. `bash scripts/run_probes.sh` with `data.max_files=8`; fill section A of the log.
3. `bash scripts/run_tiny.sh` for one seed to confirm the pipeline trains end to end.
4. Laptop check of SmolVLA: `python -m vjepa_vla.train_smolvla --set encoder.name=vjepa2 smolvla.steps=500 smolvla.max_episodes=50 smolvla.batch_size=4`, then evaluate on `libero_spatial` with `eval.n_episodes=5`. Fix any LeRobot API mismatch here before handing configs to the Vizuara team.
5. `bash scripts/finetune_vjepa.sh` on Colab; probe the fine-tuned checkpoint.
6. Hand the four `train_smolvla` configs (3 seeds each) to the Vizuara GPU team; run evaluations as checkpoints arrive.
7. Ablations from Table 2 of the paper draft, then fill the paper.

## Useful facts

- LIBERO dataset state is 8-D: eef position (3), eef axis-angle (3), gripper qpos (2). Actions are 7-D.
- V-JEPA 2 uses tubelet size 2 and patch 16 at 256 px; `VisionEncoder` pads clips to an even frame count.
- SmolVLA passes images to `embed_image` in [-1, 1] at 512 px (padded); `SwappedVision` rescales to [0, 1].
