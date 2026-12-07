# Experiment log

Copy this file to `experiments/log.md` and fill one row per run. Every row maps
to a cell of the paper: Table 1 (main results), Table 2 (ablations) or
Figure 2 (probe quality vs. success). Never delete a row; mark failed runs.

Run names follow the folders in `runs/`: `<stage>_<encoder>_<tag>_s<seed>`.

## A. Linear probes (feeds Figure 2b and Section 3.3)

| Date | Run name | Encoder | Frames | eef_pos R² | gripper R² | delta_eef R² | task acc | max_files | Notes |
|---|---|---|---|---|---|---|---|---|---|
| | probe_siglip_base_f4_s0 | SigLIP | 1 | | | | | 4 | |
| | probe_dinov2_base_f4_s0 | DINOv2 | 1 | | | | | 4 | |
| | probe_vjepa2_base_f4_s0 | V-JEPA 2 | 4 | | | | | 4 | |
| | probe_vjepa2_ft_f4_s0 | V-JEPA 2-FT | 4 | | | | | 4 | |

## B. Tiny offline policy (sanity check, not in the paper's main table)

| Date | Run name | Encoder | Seed | Steps | Final val L1 | Minutes | Notes |
|---|---|---|---|---|---|---|---|
| | tiny_siglip_base_f4_s0 | SigLIP | 0 | 3000 | | | |

## C. V-JEPA 2 fine-tuning (produces V-JEPA 2-FT, Section 3.2)

| Date | Run name | Steps | Frames | Batch | Last blocks trained | Final loss | GPU / hours | Checkpoint path |
|---|---|---|---|---|---|---|---|---|
| | vjepa2_ft_s0 | 4000 | 16 | 4 | 6 | | | runs/vjepa2_ft_s0/vjepa2_ft |

## D. SmolVLA main results (maps 1:1 to Table 1)

Success rate in %, one row per (encoder, seed). After 3 seeds, run
`python scripts/aggregate_results.py runs` and paste the mean ± 95% CI line
into Table 1.

| Date | Encoder | Tag | Seed | Train steps | Trainable params | Spatial | Object | Goal | Long | Average | Where trained | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | SigLIP | base | 0 | 30000 | | | | | | | Vizuara GPU | |
| | SigLIP | base | 1 | 30000 | | | | | | | | |
| | SigLIP | base | 2 | 30000 | | | | | | | | |
| | DINOv2 | base | 0 | 30000 | | | | | | | | |
| | DINOv2 | base | 1 | 30000 | | | | | | | | |
| | DINOv2 | base | 2 | 30000 | | | | | | | | |
| | V-JEPA 2 | base | 0 | 30000 | | | | | | | | |
| | V-JEPA 2 | base | 1 | 30000 | | | | | | | | |
| | V-JEPA 2 | base | 2 | 30000 | | | | | | | | |
| | V-JEPA 2-FT | ft | 0 | 30000 | | | | | | | | |
| | V-JEPA 2-FT | ft | 1 | 30000 | | | | | | | | |
| | V-JEPA 2-FT | ft | 2 | 30000 | | | | | | | | |

## E. Ablations (maps 1:1 to Table 2)

| Date | Variant | Seed | LIBERO-Long | Average | Notes |
|---|---|---|---|---|---|
| | V-JEPA 2-FT, 1 frame (default) | 0 | | | same as row in D |
| | V-JEPA 2-FT, 4 frames | 0 | | | |
| | V-JEPA 2-FT, 8 frames | 0 | | | |
| | V-JEPA 2-FT, 10% fine-tuning video | 0 | | | |
| | V-JEPA 2-FT, last blocks unfrozen in policy training | 0 | | | |
| | DINOv2 fine-tuned on same frames (control) | 0 | | | |

## F. Decisions and surprises

Write one line whenever you change a plan, hit a bug, or see something
unexpected. These lines become the paper's analysis section.

- YYYY-MM-DD:
