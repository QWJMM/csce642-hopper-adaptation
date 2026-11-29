# results_wide/videos/ -- rendered rollouts

Trained policies in the wide-range setting (Hopper-v5, gains [0.1, 1.5], mass [0.5, 1.5], friction [0.5, 1.5], 2M steps), read from `runs\headroom_2m\wide_gain_mass`; nothing was trained. Each clip is a **single episode** chosen by the fixed rules below; the captions say how it relates to the 10-seed averages.

### Typical case

![typical_dr_rma_oracle](./typical_dr_rma_oracle_strip.png)

Video: [typical_dr_rma_oracle.mp4](./typical_dr_rma_oracle.mp4) (real time) · [0.25x slow motion](./typical_dr_rma_oracle_slow.mp4)

*Single episode. On this parameter set the 10-seed mean returns are DR 1260.2, RMA 1519.6, Oracle 1334.6 (Oracle − DR = +74.3); the ranking of the methods in this episode is the reverse of the 10-seed average.*

### Largest-gap case (largest Oracle − DR)

![largest_gap_dr_rma_oracle](./largest_gap_dr_rma_oracle_strip.png)

Video: [largest_gap_dr_rma_oracle.mp4](./largest_gap_dr_rma_oracle.mp4) (real time) · [0.25x slow motion](./largest_gap_dr_rma_oracle_slow.mp4)

*Single episode. The selected Oracle seed falls at t = 331; RMA lasts until the time limit in this episode. On this parameter set the 10-seed mean returns are DR 821.3, RMA 1531.1, Oracle 1589.2 (Oracle − DR = +767.9). Do not use this single episode to compare RMA with Oracle.*

### Failure case (infeasible parameter set)

![failure_dr_rma_oracle](./failure_dr_rma_oracle_strip.png)

Video: [failure_dr_rma_oracle.mp4](./failure_dr_rma_oracle.mp4) (real time) · [0.25x slow motion](./failure_dr_rma_oracle_slow.mp4)

*Single episode on an infeasible parameter set (best return of any method and seed: 344.4 < 500). 10-seed mean returns on this set: DR 327.1, RMA 330.5, Oracle 329.4.*

### Abrupt change (leg gain 1.0 → 0.3 at t = 150)

![abrupt_change_rma_single](./abrupt_change_rma_single.gif)

Video: [abrupt_change_rma_single.mp4](./abrupt_change_rma_single.mp4) (real time) · [0.25x slow motion](./abrupt_change_rma_single_slow.mp4) · comic strip: [abrupt_change_rma_single_strip.png](./abrupt_change_rma_single_strip.png)

*The fall at t = 328 also happens without the change (same model, same episode seed); this clip only shows how the estimate changes. The estimate rises again (from about 0.2 at t≈285 to about 0.54 at t=327) in the last ~40 steps before the fall; we have not tested the cause.*

Two-panel version (same RMA model with online ẑ vs. with the fixed nominal z, same episode seed):

![abrupt_change_rma](./abrupt_change_rma_strip.png)

Video: [abrupt_change_rma.mp4](./abrupt_change_rma.mp4) (real time) · [0.25x slow motion](./abrupt_change_rma_slow.mp4)

*The fall at t = 328 also happens without the change (same model, same episode seed); this clip only shows how the estimate changes. The fall times of the two panels come from single episodes and cannot be used to compare methods. The estimate rises again (from about 0.2 at t≈285 to about 0.54 at t=327) in the last ~40 steps before the fall; we have not tested the cause.*

## Selection rules (fixed in advance, applied to the evaluation CSVs, never to the frames)

- **Seed**: per method, the seed whose mean return over the 50 parameter sets is the 5th lowest of 10 (lower median; ties -> smaller seed number). The RMA clips use RMA's deployed z_hat evaluation.
- **Episode seed**: the first episode seed of that parameter set in the main evaluation, `eval_seed + 1000 * param_idx` with eval_seed = 20260923. Abrupt change: the first episode seed of the main nominal evaluation, `eval_seed + 7` = 20260930.
- **Typical**: among the feasible parameter sets, the one whose Oracle − DR (each method averaged over its 10 seeds) is the lower median (ties -> smaller index).
- **Largest gap**: the parameter set with the largest Oracle − DR over all 50 sets (titled "Largest-gap case").
- **Failure**: among the infeasible sets, the one whose best return over all methods and seeds is lowest.
- Infeasible = best return of any method and seed < 500 (scripts/analyze_gap.py rule), recomputed from the evaluation CSVs of nominal, dr, oracle, history_mlp, hmlp_frozen, rma, rma_true_z, rma_const_z: sets [1, 3, 9, 19, 21, 26, 34, 44] (identical to `results_wide/infeasible_sets.csv`, checked).
- Abrupt change: nominal parameters (gains, mass, friction = 1.0); at t = 150 the leg actuator gain drops to 0.3 (applied before the action of step 150). The two-panel version uses the same RMA model and episode seed for both panels; the single-panel version is the same RMA (online ẑ) episode rendered larger.

## Seeds used

| Method | Seed used | Seed means over the 50 sets (sorted ascending) |
|---|---|---|
| DR | 7 | 9: 505.4, 1: 525.1, 5: 540.9, 2: 547.5, 7: 595.9, 8: 601.9, 10: 650.9, 3: 711.5, 4: 850.0, 6: 1000.5 |
| RMA | 7 | 2: 553.3, 9: 674.7, 1: 681.8, 10: 703.7, 7: 710.3, 8: 783.3, 4: 792.6, 3: 803.0, 5: 804.7, 6: 837.7 |
| Oracle | 3 | 7: 659.4, 4: 680.9, 10: 716.7, 9: 750.6, 3: 752.7, 1: 797.8, 2: 838.2, 8: 854.5, 6: 884.5, 5: 939.1 |

## Clips

| Clip | Parameter set | Parameters | Episode seed | Oracle − DR (10-seed mean) | 10-seed mean returns |
|---|---|---|---|---|---|
| `typical_dr_rma_oracle` | #15 | gains: thigh 1.379, leg 0.464, foot 1.042; mass 1.121; friction 0.868 | 20275923 | +74.3 | DR 1260.2, RMA 1519.6, Oracle 1334.6 |
| `largest_gap_dr_rma_oracle` | #32 | gains: thigh 0.592, leg 0.979, foot 0.623; mass 0.949; friction 0.954 | 20292923 | +767.9 | DR 821.3, RMA 1531.1, Oracle 1589.2 |
| `failure_dr_rma_oracle` | #9 | gains: thigh 1.172, leg 0.628, foot 0.264; mass 0.677; friction 1.404 | 20269923 | +2.3 | DR 327.1, RMA 330.5, Oracle 329.4 |
| `abrupt_change_rma` | nominal (all 1.0) | gains: thigh 1.000, leg 1.000, foot 1.000; mass 1.000; friction 1.000 | 20260930 | – | – |

Episodes shown (return and length of the rendered episode itself):

| Clip | Method | Seed | Return | Length | Fell |
|---|---|---|---|---|---|
| `typical_dr_rma_oracle` | DR | 7 | 1933.3 | 598 | yes |
| `typical_dr_rma_oracle` | RMA | 7 | 1030.3 | 320 | yes |
| `typical_dr_rma_oracle` | Oracle | 3 | 1188.7 | 364 | yes |
| `largest_gap_dr_rma_oracle` | DR | 7 | 716.4 | 262 | yes |
| `largest_gap_dr_rma_oracle` | RMA | 7 | 2515.9 | 1000 | no (time limit) |
| `largest_gap_dr_rma_oracle` | Oracle | 3 | 915.5 | 331 | yes |
| `failure_dr_rma_oracle` | DR | 7 | 345.2 | 141 | yes |
| `failure_dr_rma_oracle` | RMA | 7 | 332.8 | 135 | yes |
| `failure_dr_rma_oracle` | Oracle | 3 | 333.2 | 144 | yes |
| `abrupt_change_rma` | RMA | 7 | 1085.9 | 328 | yes |
| `abrupt_change_rma` | RMA (nominal z) | 7 | 1275.7 | 379 | yes |

## Checks

- `return_check.csv`: for every (method, seed, parameter set, episode seed) of the typical, largest-gap and failure clips the rendered episode's return equals the main evaluation (`eval_train_range*.csv`, episode 0) within 1e-6 and the length is identical; the script stops before writing any video otherwise.
- Every rendered episode is also run without rendering; observations, actions and rewards must be bit-for-bit identical (rendering does not change the trajectory). The single-panel abrupt-change episode is also identical to the two-panel one.
- Abrupt change: without the change, the same model and episode seed reproduce episode 0 of the main nominal evaluation (`eval_nominal.csv` / `eval_nominal_const_z.csv`), and the change episode is identical to it before t = 150 (`manifest.json`, `controls_without_change`).

## What the frames show

- Camera: Hopper-v5's default tracking camera, identical for every method; 384x384 px per panel (720x720 in the single-panel abrupt-change video).
- Real-time videos: one frame every 4 simulation steps (dt = 0.008 s) at 31.25 fps. `*_slow.mp4`: every simulation step at the same fps, i.e. 0.25x speed (reduced resolution only if a file would exceed ~5 MB; see the links above).
- Corner text: method, seed, step t and the return accumulated so far in this episode. When an episode ends by falling, its last frame is held and marked "fell at t = ..."; an episode that reaches the 1000-step limit is marked "time limit". Every video ends with the last frame held for 1.5 s. Abrupt-change videos: the frame at t = 150 is held for 1 s with the banner "leg motor weakened: gain 1.0 → 0.3", then playback continues. The caption under each video is the same as in this README.
- Comic strips: typical / largest-gap / failure: 6 equally spaced frames from t = 0 to the episode's last frame (rounded to whole steps), step under each frame. Abrupt change: t = 100, 150, 200, 300 and the last frame, with the leg-gain curve below.
- Leg-gain curve: z_hat (and, as a reference, the true z = mu(e), "probe floor") decoded to the leg gain with the linear probe of `dr_adapt/eval/zdiag.py` (the same probe as `zprobe.csv`; held-out R² for the leg gain 0.990). Values: `abrupt_change_rma_gain_curve.csv`.
- GIFs: the three-panel and two-panel GIFs (480 px wide) are kept as files but not shown here; the single-panel abrupt-change GIF is 720 px wide.
- `steps/<clip>__<method>.csv`: per step action, reward, cumulative return, fell flag and (RMA) z_hat.

## Regenerate

`PYTHON=.venv/Scripts/python.exe bash scripts/report/make_videos.sh` (needs `pip install -e ".[video]"`; a few minutes on the development laptop). Single episodes: `render_rollouts.py single --help`.

## Files

| File | Size | In git |
|---|---|---|
| `abrupt_change_rma.gif` | 1.29 MB | yes |
| `abrupt_change_rma.mp4` | 0.70 MB | yes |
| `abrupt_change_rma_gain_curve.csv` | 0.01 MB | yes |
| `abrupt_change_rma_single.gif` | 1.54 MB | yes |
| `abrupt_change_rma_single.mp4` | 0.78 MB | yes |
| `abrupt_change_rma_single_slow.mp4` | 2.07 MB | yes |
| `abrupt_change_rma_single_strip.pdf` | 0.07 MB | yes |
| `abrupt_change_rma_single_strip.png` | 0.32 MB | yes |
| `abrupt_change_rma_slow.mp4` | 1.89 MB | yes |
| `abrupt_change_rma_strip.pdf` | 0.10 MB | yes |
| `abrupt_change_rma_strip.png` | 0.51 MB | yes |
| `failure_dr_rma_oracle.gif` | 0.29 MB | yes |
| `failure_dr_rma_oracle.mp4` | 0.39 MB | yes |
| `failure_dr_rma_oracle_slow.mp4` | 0.93 MB | yes |
| `failure_dr_rma_oracle_strip.pdf` | 0.15 MB | yes |
| `failure_dr_rma_oracle_strip.png` | 0.69 MB | yes |
| `largest_gap_dr_rma_oracle.gif` | 1.83 MB | yes |
| `largest_gap_dr_rma_oracle.mp4` | 1.42 MB | yes |
| `largest_gap_dr_rma_oracle_slow.mp4` | 4.04 MB | yes |
| `largest_gap_dr_rma_oracle_strip.pdf` | 0.15 MB | yes |
| `largest_gap_dr_rma_oracle_strip.png` | 0.71 MB | yes |
| `manifest.json` | 0.02 MB | yes |
| `return_check.csv` | 0.00 MB | yes |
| `typical_dr_rma_oracle.gif` | 1.11 MB | yes |
| `typical_dr_rma_oracle.mp4` | 1.11 MB | yes |
| `typical_dr_rma_oracle_slow.mp4` | 3.29 MB | yes |
| `typical_dr_rma_oracle_strip.pdf` | 0.15 MB | yes |
| `typical_dr_rma_oracle_strip.png` | 0.71 MB | yes |
| `steps/<clip>__<method>.csv` | 0.43 MB total | yes |

