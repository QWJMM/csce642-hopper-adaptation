# dr_adapt: adapting to randomized dynamics on Hopper-v5

CSCE 642 (Deep RL) course project. We train PPO policies on MuJoCo **Hopper-v5** whose motor
gains, mass and friction are randomized, and ask: **does knowing (or inferring) the dynamics
parameters help beyond plain domain randomization (DR)?** We compare DR, a policy that reads
the last 50 steps of history (**History-MLP**), explicit adaptation with privileged
supervision (**RMA**), and two references (**Nominal**, **Oracle**). A second part tests a leg
motor that weakens **during** an episode, and a DR variant trained on such motor drops.

**Conclusion.**
- A history window by itself does not help PPO, and the end-to-end-learned encoder carries no
  linearly decodable parameter information.
- In the default range, Oracle − DR is small and not significant (≈10% of DR's return).
- In the wide range (main result), Oracle leads DR significantly (≈21%). RMA closes about 60%
  of that gap in return, with a wide interval (normalized score 0.61 [−0.51, 1.29]), and about
  90% in return per step (0.92 [0.66, 1.16]). Its return gain over the same
  models run with a fixed nominal z is significant (paired), i.e. it comes from the online
  estimate.
- End-to-end History-MLP stops ~91% of its PPO updates early on `target_kl` in both settings.
- Mid-episode motor drops (wide range): giving RMA its privileged latent, or the Oracle its true
  parameters, at the moment of a drop does not change post-drop return (all paired intervals
  contain 0). A screen of nine single-actuator drops shows why: a drop either costs DR and Oracle
  almost nothing (e.g. leg gain 1.0 → 0.3) or leaves the robot in dynamics in which no policy keeps
  hopping even when those dynamics hold from the first step (foot at any level, leg or thigh → 0).
  Retraining DR and Oracle with random drops on all three actuators did not change this.

The numbers behind each statement are in [Key results](#key-results) and
[Motor-drop experiments](#motor-drop-experiments).

## Videos

Video: *(YouTube link to be added)*. The clips, GIFs and comic strips are not tracked in git;
`PYTHON=.venv/Scripts/python.exe bash scripts/report/make_videos.sh` regenerates them in
`results_wide/videos/` from the checkpoints (needs `.[video]`). Their selection rules, seeds and
captions are tracked in `results_wide/videos/README.md` and `results_wide/videos/manifest.json`.

Abrupt-change clip: at t = 150 the leg motor is weakened (gain 1.0 → 0.3). The leg gain decoded from RMA's online
ẑ moves from 1.15 at t = 149 to 0.19 at t = 200 (true gain 0.3; decoding the true z gives
0.21), so the estimate follows the change within about 50 steps. This is a single episode;
the fall at t = 328 also happens without the change.
*Source: `results_wide/videos/manifest.json`, `results_wide/videos/abrupt_change_rma_gain_curve.csv`.*

Each clip below is **a single episode and must not be used to compare methods**; the captions
give the 10-seed averages on the same parameter set. All clips were selected by rules fixed in
advance (lower-median seed; typical / largest-gap / failure parameter set from the evaluation
CSVs, never from the frames).

| Typical case | Largest-gap case | Failure case |
|---|---|---|
| Single episode. 10-seed means on this set: DR 1260.2, RMA 1519.6, Oracle 1334.6 (Oracle − DR = +74.3); this episode's ranking is the reverse. | Single episode. Oracle (selected seed) falls at t = 331, RMA reaches the time limit. 10-seed means: DR 821.3, RMA 1531.1, Oracle 1589.2 (Oracle − DR = +767.9). Do not use it to compare RMA with Oracle. | Single episode on an infeasible set (best return of any method and seed 344.4 < 500). 10-seed means: DR 327.1, RMA 330.5, Oracle 329.4. |

*Source of the captions: `results_wide/videos/manifest.json` / `results_wide/videos/README.md`.*

## Key results

Evaluation is deterministic on 50 parameter sets drawn from the training range (2 episodes
each). Each seed is averaged over the 50 sets; intervals are Welch t 95% over seeds unless
marked *paired* (same trained models). **No multiple-comparison correction** is applied.

### Wide range (main result)

Gains [0.1, 1.5], mass [0.5, 1.5], friction [0.5, 1.5]; 2M steps; `target_kl = 0.02`;
**10 seeds** per method. *Source: `results_wide/pairwise.md` / `.csv`.*

| Comparison | Return | Return per step |
|---|---|---|
| DR − Nominal | +181.4 [36.4, 326.4] | +0.076 [−0.135, 0.287] |
| Oracle − DR | **+134.5 [9.7, 259.2]** | **+0.193 [0.094, 0.292]** |
| RMA − DR | +81.6 [−41.9, 205.0] | **+0.177 [0.074, 0.280]** |
| History-MLP − DR | −63.8 [−181.0, 53.3] | +0.114 [0.006, 0.222] |
| RMA − RMA (nominal z), *paired* | **+119.0, paired [61.6, 176.4]** (Welch [35.5, 202.4]) | +0.028, paired [−0.009, 0.066] |
| RMA (true z) − RMA, *paired* | +104.0, paired [39.0, 169.0] (Welch [−14.4, 222.4]) | +0.057, paired [0.008, 0.106] |

- Mean return: DR 653.0, Oracle 787.4, RMA 734.5, History-MLP 589.1, Nominal 471.6
  (`results_wide/main_table.md`). Oracle − DR is 134.5 / 653.0 ≈ 21% of DR.
- Normalized score (M − DR)/(Oracle − DR), bootstrap 95%: RMA **0.606 [−0.506, 1.291]** on
  return and **0.918 [0.664, 1.160]** on return per step; the denominator is flagged stable
  (`results_wide/normalized_score.md`, `results_wide/normalized_score_return_per_step.md`).
- 8 of 50 parameter sets are infeasible: no method or seed reaches a return of 500. Removing
  them changes no direction and one Welch significance verdict
  (`results_wide/pairwise_feasible_only.md`).

### KL early stopping (PPO `target_kl = 0.02`, 10 update epochs)

Share of PPO iterations stopped before 10 epochs, and mean epochs done (mean [t 95%] over seeds;
RMA: phase 1 only). *Source: `results_wide/kl_early_stop.md` (10 seeds),
`results_replication/kl_early_stop.md` (default range, 20 seeds).*

| Method | Early stop, wide | Epochs, wide | Early stop, default | Epochs, default |
|---|---|---|---|---|
| Nominal | 0.341 [0.300, 0.381] | 8.55 | 0.342 [0.313, 0.370] | 8.50 |
| DR | 0.219 [0.169, 0.269] | 9.22 | 0.181 [0.155, 0.207] | 9.36 |
| Oracle | 0.323 [0.264, 0.383] | 8.84 | 0.345 [0.322, 0.368] | 8.71 |
| History-MLP (learned encoder) | **0.916 [0.913, 0.920]** | **3.61** | **0.914 [0.909, 0.919]** | **3.66** |
| History-MLP (frozen encoder) | 0.174 [0.122, 0.226] | 9.40 | 0.196 [0.171, 0.222] | 9.32 |
| RMA (phase 1) | 0.290 [0.276, 0.303] | 8.93 | 0.311 [0.292, 0.330] | 8.83 |

The same pattern holds in both settings: History-MLP − DR early-stop fraction is +0.698
[0.648, 0.748] (wide) and +0.733 [0.707, 0.759] (default), while frozen − DR is not significant
in either (−0.044 [−0.111, 0.022]; +0.015 [−0.020, 0.051]).

### Default range (control)

Gains [0.3, 1.3], mass [0.7, 1.3], friction [0.5, 1.5]; 2M steps; **20 seeds** (Windows
replication). *Source: `results_replication/pairwise.md` / `.csv`.*

| Comparison | Return | Return per step |
|---|---|---|
| RMA − History-MLP | +312.8 [238.8, 386.8] | +0.102 [0.063, 0.141] |
| RMA − History-MLP (frozen) | +214.7 [97.6, 331.8] | +0.184 [0.124, 0.245] |
| History-MLP − DR | −247.6 [−419.0, −76.2] | +0.045 [−0.004, 0.095] |
| Oracle − DR | +95.0 [−85.8, 275.9] | +0.103 [0.047, 0.159] |
| RMA − DR | +65.2 [−112.9, 243.2] | +0.147 [0.104, 0.190] |

- Oracle − DR is 95.0 / 982.5 ≈ 10% of DR's mean return (`results_replication/main_table.md`);
  the normalized-score denominator is flagged unstable (`results_replication/normalized_score.md`).
- History-MLP (frozen) − DR: −149.6 [−340.7, 41.6] (`results_replication/pairwise.csv`).
- The two settings side by side: [`results_wide/comparison_narrow_vs_wide.md`](results_wide/comparison_narrow_vs_wide.md)
  (figure `fig_narrow_vs_wide.png`, regenerated by `make_wide_assets.sh`).

**Linear probes (default range only).** Ridge R² of the 5 dynamics parameters, mean over
parameters: the learned History-MLP actor encoder −0.017 [−0.024, −0.011], an untrained random
encoder −0.016 [−0.022, −0.009], RMA's ẑ 0.669 [0.639, 0.699] (its mass dimension only 0.169).
*Source: [`results_replication/probe_r2.csv`](results_replication/probe_r2.csv).*

**Phase 3 (default range only).** Extrapolation (11 conditions: nominal plus 10 outside the
training range) and a mid-episode gain drop at T0 = 150 / 300. The report contains 468 unadjusted pairwise intervals, so single
differences are exploratory. *Source: [`results_replication/phase3_summary.md`](results_replication/phase3_summary.md),
`results_replication/phase3_plotted.csv`.*

**History-MLP KL variants (default range, earlier machine, 5 seeds).** Mean training return over
2M steps: target_kl 0.02 661.3 (10 seeds), target_kl 0.05 606.2, no target_kl 473.0. The run
directories are not in this repository. *Source: [`results_kl_variants/`](results_kl_variants/README.md).*

## Methods

| Config name | Sees history | Privileged info | Description |
|---|---|---|---|
| `nominal` | no | no | PPO trained only on the nominal dynamics; lower reference. |
| `dr` | no | no | PPO on randomized dynamics, memoryless 64×64 MLP. |
| `history_mlp` | yes (50 steps) | no | Actor and critic each get a temporal-conv history encoder (8-d output) trained end-to-end by PPO. |
| `history_mlp_frozen` | yes (50 steps) | no | Same as `history_mlp`, but both encoders stay at their random initialization (control). |
| `rma` | yes (50 steps) | training only | Phase 1: policy trained with z = μ(e). Phase 2: encoder φ regressed onto μ(e); deployed with ẑ = φ(history). Evaluation-only variants of the same models: `rma_true_z` (z = μ(e), privileged) and `rma_const_z` (z = μ(e_nominal)). |
| `oracle` | no | yes (train + test) | Observation augmented with the true normalized parameters e; upper reference. |

All methods share the PPO hyperparameters in `dr_adapt/configs/ppo_mujoco.yaml` (CleanRL
MuJoCo defaults plus `target_kl = 0.02`).

## Setup

```bash
python -m venv .venv               # Python >= 3.11
source .venv/Scripts/activate      # Windows Git Bash; macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                   # editable install (scripts/ and tests/ import dr_adapt)
pip install -e ".[video]"          # optional: imageio + imageio-ffmpeg, only for the videos
pytest -q                          # fast tests; add --runslow for the slow smoke tests
```

On Windows we use native Python with **Git Bash** for the shell scripts and set
`PYTHON=.venv/Scripts/python.exe` (macOS/Linux: `PYTHON=.venv/bin/python`).

Versions used for the wide-range runs and the replication (Windows, 2026-10):

| Package | Version | Package | Version |
|---|---|---|---|
| Python | 3.12.10 | torch | 2.14.0 (CPU) |
| gymnasium | 1.3.0 | mujoco | 3.14.0 |
| numpy | 2.5.3 | pandas | 2.3.3 |
| rliable | 1.2.0 | arch | 7.2.0 |
| scipy | 1.18.1 | matplotlib | 3.11.2 |
| imageio | 2.38.0 | imageio-ffmpeg | 0.6.0 |

`requirements.txt` pins `pandas<3`: rliable 1.2 needs `arch<8`, which fails to import under pandas 3.

## Reproducing the results

Commands run from the repository root; outputs go to `runs/`. The batch scripts
skip finished runs and refuse to reuse a run whose `config.yaml` differs from the requested
settings. **On our laptop at most ~6 training jobs ran at once; 10 History-MLP or RMA jobs in
parallel ran out of memory.** `PARALLEL` does not change the results.

**Wide range (main).** These settings match each run's `config.yaml`; the exact command line was
not recorded. `rma_true_z` / `rma_const_z` are evaluated automatically for every `rma` run.

```bash
PYTHON=.venv/Scripts/python.exe ENV_ID=Hopper-v5 GAIN_RANGE="0.1 1.5" MASS_RANGE="0.5 1.5" \
  METHODS="nominal dr oracle history_mlp history_mlp_frozen rma" SEEDS="1 2 3 4 5 6 7 8 9 10" \
  STEPS=2000000 PARALLEL=5 OUT=runs/headroom_2m/wide_gain_mass bash scripts/gap_test.sh
```

**Default range (control).** Default ranges (no `GAIN_RANGE` / `MASS_RANGE`), 20 seeds. The frozen
control lives in its own directory with a copy of the evaluation parameter sets.

```bash
export PYTHON=.venv/Scripts/python.exe ENV_ID=Hopper-v5 STEPS=2000000 PARALLEL=5
SEEDS="$(seq -s ' ' 1 20)"
METHODS="nominal dr oracle history_mlp rma" SEEDS="$SEEDS" OUT=runs/screen_hopper bash scripts/gap_test.sh
mkdir -p runs/hmlp_frozen && cp runs/screen_hopper/eval_params.json runs/hmlp_frozen/
METHODS=history_mlp_frozen SEEDS="$SEEDS" OUT=runs/hmlp_frozen bash scripts/gap_test.sh
```

Probes, history ablation and Phase 3 (default range) are run with `scripts/diagnose/probe_history.py`,
`scripts/diagnose/history_ablation.py` and `scripts/phase3.sh`; the usage is in each script's header.

**Analysis and report assets** (read-only; never train):

| Command | Output |
|---|---|
| `.venv/Scripts/python.exe scripts/report/check_completeness.py --root runs/headroom_2m/wide_gain_mass` | checks every (method, seed) run is trained, evaluated and uses the same ranges |
| `PYTHON=.venv/Scripts/python.exe bash scripts/report/make_wide_assets.sh` | `results_wide/` (completeness check, full analysis, KL, tables, figures) |
| `.venv/Scripts/python.exe scripts/report/make_report_assets.py --out results_replication` | `results_replication/` (default range) |
| `PYTHON=.venv/Scripts/python.exe bash scripts/report/make_videos.sh` | `results_wide/videos/` (needs `.[video]`) |

Each results directory has a README listing every file, its inputs and the statistics used.

## Repository layout

| Path | Contents |
|---|---|
| `dr_adapt/` | Package: environments and randomization wrappers, PPO / RMA / models, evaluation, probes, report helpers, YAML configs. |
| `scripts/` | Entry points (`train.py`, `evaluate.py`, `analyze_gap.py`, ...) and batch scripts (`gap_test.sh`, `run_one.sh`, `phase3.sh`). |
| `scripts/diagnose/` | Evaluation-only diagnostics: KL early stopping, probes, history and Oracle ablations. |
| `scripts/report/` | Report builders: `make_report_assets.py`, `make_wide_assets.sh`, `check_completeness.py`, `render_rollouts.py`, `make_videos.sh`. |
| `tests/` | pytest suite. |
| `results_wide/` | **Main results**: wide range, 10 seeds; `videos/` holds the video selection rules and captions. |
| `results_motor_drop/` | Mid-episode motor drops: RMA latent interventions, motor-drop-trained DR, stress grid, ensembles. |
| `results_replication/` | Default range, 20 seeds. |
| `results_kl_variants/` | Training-return summaries of the History-MLP KL variants (runs not included). |
| `runs/` | Trained checkpoints (`model.pt`, `obs_rms.npz`), `config.yaml`, training logs and per-run evaluation CSVs. Smoke runs and large diagnostic dumps (`zhat_error.csv`, per-step Phase 3 rewards, probe features) are not tracked and are regenerated by the diagnostics. |

## Known limitations

- **One environment** (Hopper-v5).
- **Wide range: only 10 seeds.** RMA − DR on return is not significant (+81.6 [−41.9, 205.0]).
- **8 of 50 wide-range parameter sets are infeasible** for every method and seed
  (`results_wide/infeasible_sets.csv`).
- **The KL mechanism is correlational.** Early-stop rates coincide with History-MLP's poor
  results, but no experiment isolates them as the cause.
- **Motor-drop tests use one drop time** (action 150), nominal initial dynamics (except the
  stress grid) and a 200-action window. The RMA latent-intervention result is conditional on the
  85 of 100 resets that reach the intervention. No drop was found that is both costly and
  recoverable; the screen was added after the first drop experiments, and its two selected drops
  were confirmed on new reset seeds.
- Phase 3 extrapolation, probes and history-input ablations are limited to the default range.
- **Videos are single episodes**, for illustration only.
- No multiple-comparison correction anywhere; the number of intervals is stated with each table.

## Motor-drop experiments

Wide-range models only. All drops happen at action index 150 from nominal initial dynamics (except
the stress grid, which varies mass × friction × initial leg gain). Window = 200 actions from the
drop; all resets included, reward 0 after termination; paired 95% t intervals over training seeds.
*Source and per-file description: [`results_motor_drop/README.md`](results_motor_drop/README.md).*

**Headroom screen and feasibility** (`results_motor_drop/drop_screen/`, `drop_feasibility/`):
drop minus matched no-drop control, 10 seeds × 5 resets; survival = share of 350-action episodes
alive when the post-drop gain is set from the first step (static DR / Oracle; no change: 68% / 54%).

| Drop | DR | Oracle | Survival from step 0 (DR / Oracle) |
|---|---|---|---|
| leg → 0.3 | −5.9 [−15.2, 3.4] | +11.8 [−21.9, 45.5] | 64% / 60% |
| leg → 0.1 | −62.6 [−137.8, 12.6] | −16.7 [−57.0, 23.6] | 40% / 30% |
| thigh → 0.3 | +3.3 [−9.2, 15.7] | −10.7 [−41.9, 20.5] | 74% / 54% |
| thigh → 0.1 | −0.9 [−25.7, 23.8] | −123.4 [−236.0, −10.7] | 42% / 16% |
| leg → 0 | −226.8 [−366.4, −87.2] | −244.4 [−375.7, −113.1] | 0% / 2% |
| thigh → 0 | −331.9 [−543.0, −120.7] | −418.3 [−530.0, −306.7] | 0% / 8% |
| foot → 0.3 / 0.1 / 0 | −348.0 / −400.1 / −412.7 | −436.8 / −473.8 / −486.6 | ≤ 4% |

**Retraining with random drops on all three actuators** (`results_motor_drop/actuator_drop/`,
confirmatory test on new resets, 10 seeds × 10 resets): drop-trained minus static, post-drop reward:

| Drop | DR | Oracle |
|---|---|---|
| foot → 0.3 | +4.1 [−63.8, 71.9] | −8.1 [−43.8, 27.6] |
| thigh → 0 | −21.5 [−251.9, 208.9] | +107.3 [−12.9, 227.5] |

No policy survives the window after the foot drop. Static wide-range return, drop-trained minus
static: DR +103.6 [−38.1, 245.3], Oracle −9.7 [−138.3, 118.9]
(`results_motor_drop/actuator_drop/static_summary.csv`).

**Shared-prefix RMA latent interventions** (9 seeds with eligible resets;
`results_motor_drop/latent_switch_summary.csv`), 200-step return after the drop:

| Comparison | Difference |
|---|---|
| online − frozen | −7.2 [−26.4, 12.0] |
| privileged − frozen | −15.5 [−43.9, 12.8] |
| privileged − online | −8.4 [−39.5, 22.8] |

**DR trained with random motor drops vs original DR** (10 seeds, paired;
`results_motor_drop/motor_drop_grid_10seed/paired_summary.csv`,
`results_motor_drop/motor_drop_10seed/paired_summary.csv`):

| Metric | Original DR | Drop-trained DR | Difference |
|---|---|---|---|
| Stress grid: post-drop return | 307.1 | 341.3 | +34.1 [−96.8, 165.1] |
| Stress grid: no-drop window return | 314.7 | 364.1 | +49.4 [−91.8, 190.7] |
| Stress grid: drop − no-drop | −7.5 | −22.8 | −15.3 [−40.5, 9.9] |
| Stress grid: post-drop survival | 15.3% | 22.0% | +6.8 [−9.8, 23.3] pp |
| Nominal test: post-drop return | 616.6 | 525.2 | −91.4 [−261.5, 78.6] |
| Static wide-range return | 653.0 | 735.0 | +82.1 [−43.1, 207.3] |

Commands (models from `runs/headroom_2m/wide_gain_mass/` and `runs/motor_drop_training/`):

```bash
PY=.venv/Scripts/python.exe
$PY scripts/report/evaluate_hopper_motor_drop.py   --repo . --out results_motor_drop
$PY scripts/report/evaluate_hopper_latent_switch.py --repo . --out results_motor_drop
$PY scripts/report/summarize_hopper_motor_drop.py  --runs runs/motor_drop_training --out results_motor_drop/motor_drop_10seed --seeds 1 2 3 4 5 6 7 8 9 10
$PY scripts/report/evaluate_motor_drop_grid.py     --repo . --trained runs/motor_drop_training --out results_motor_drop/motor_drop_grid_10seed --seeds 1 2 3 4 5 6 7 8 9 10
$PY scripts/report/evaluate_dr_ensemble.py         --repo . --trained runs/motor_drop_training --out results_motor_drop/motor_drop_ensemble
$PY scripts/report/validate_dr_ensemble.py         --repo . --trained runs/motor_drop_training --out results_motor_drop/motor_drop_ensemble_holdout --method motor_drop
$PY scripts/report/validate_dr_ensemble.py         --repo . --trained runs/motor_drop_training --out results_motor_drop/motor_drop_ensemble_holdout --method baseline
$PY scripts/report/evaluate_oracle_motor_drop.py  --repo . --out results_motor_drop/oracle_motor_drop
$PY scripts/report/screen_motor_drop_headroom.py  --repo . --out results_motor_drop/drop_screen
$PY scripts/report/evaluate_actuator_drop.py      --repo . --out results_motor_drop/actuator_drop
$PY scripts/report/evaluate_drop_feasibility.py   --repo . --out results_motor_drop/drop_feasibility
$PY scripts/report/plot_hopper_report.py           --repo .
# retrain DR and Oracle with random drops on all three actuators (20 runs x 2M steps; ~6-8 h at PARALLEL=10):
PYTHON=$PY PARALLEL=10 bash scripts/report/run_actuator_drop.sh
# retrain one motor-drop seed (2M steps; refuses an existing seed directory):
$PY scripts/report/train_hopper_motor_drop.py      --repo . --out runs/motor_drop_reproduction --seed 1
```

`plot_hopper_report.py` writes the report figures (`hopper_wide_returns.png`,
`rma_paired_latents.png`, `drop_screen.png`) to `report/report_plots/` (not tracked) and needs the
Times New Roman font.

## Attribution

- `dr_adapt/algos/ppo.py` is adapted from **CleanRL**'s `ppo_continuous_action.py`
  (https://github.com/vwxyzjn/cleanrl, MIT License, Copyright (c) 2019 CleanRL developers);
  the file header keeps the license and lists our modifications.
- Aggregate statistics (IQM, stratified bootstrap) use **rliable** (Agarwal et al., NeurIPS 2021).
- Simulation uses **Gymnasium** and **MuJoCo**.
- The adaptation method follows **RMA** (Kumar et al., "RMA: Rapid Motor Adaptation for Legged
  Robots", RSS 2021).
- **AI tools:** OpenAI Codex and Claude Code were used as coding assistants for the training,
  evaluation and plotting code, the tests, and running analyses. The students designed the
  experiments, reviewed all generated code and verified every reported number against the stored
  results.
