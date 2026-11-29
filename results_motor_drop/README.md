# results_motor_drop/ -- in-episode motor-drop experiments

All experiments use the wide-range models in `runs/headroom_2m/wide_gain_mass/` (gains [0.1, 1.5],
mass [0.5, 1.5], friction [0.5, 1.5]) and the ten motor-drop-trained DR runs in
`runs/motor_drop_training/seed_1` ... `seed_10`. Checkpoints, configurations and per-run CSVs of
both are in the repository. Commands run from the repository root.

Common conventions:

- **Drop**: the leg-motor gain is multiplied by a factor at a fixed action index; every drop
  rollout has a matched no-drop control with the same reset seed.
- **Window**: the 200 actions starting at the intervention. `*_return` is the reward collected in
  that window and `*_survival` whether the episode is still alive at its end. All resets are
  included; reward after termination counts as zero. `reached` is whether the episode reached the
  intervention at all.
- **`return_effect` / `survival_effect`**: drop minus matched no-drop control, per reset.
- **Intervals**: 95% t intervals over training-seed means; comparisons between the two DR recipes
  and between RMA latent sources are paired over training seeds. No multiple-comparison correction.

## Motor-drop training

DR trained with scheduled leg-motor drops: on about half of resets one drop at an action index
uniform on 50..140, multiplier uniform on [0.4, 0.8]; otherwise identical to the original DR
(same PPO settings, 1,998,848 interactions). Each run also evaluates itself and the original DR
seed on the 50 static parameter sets and on the nominal motor-drop test below.

    .venv/Scripts/python.exe scripts/report/train_hopper_motor_drop.py --repo . --out runs/motor_drop_reproduction --seed 1
    .venv/Scripts/python.exe scripts/report/summarize_hopper_motor_drop.py --runs runs/motor_drop_training --out results_motor_drop/motor_drop_10seed --seeds 1 2 3 4 5 6 7 8 9 10

| File | Content |
|---|---|
| `motor_drop_10seed/seed_differences.csv` | per training seed: original DR, motor-drop-trained DR and their difference for every metric |
| `motor_drop_10seed/paired_summary.csv` | paired means and intervals over 10 seeds (static return, nominal motor-drop metrics) |

Inputs: `runs/motor_drop_training/seed_*/{static,motor_drop,baseline_motor_drop}.csv`.
The trainer refuses to write into an existing seed directory, so use a new `--out`.

## Nominal motor drop (DR, RMA)

Nominal initial dynamics, leg gain 1.0 -> 0.3 at action index 150, 10 resets per training seed.

    .venv/Scripts/python.exe scripts/report/evaluate_hopper_motor_drop.py --repo . --out results_motor_drop

| File | Content |
|---|---|
| `abrupt_change_episodes.csv` | one row per (method, training seed, reset) |
| `abrupt_change_seeds.csv` | training-seed means, with drop-minus-control effects |
| `abrupt_change_summary.csv` | method means and intervals; input of the abrupt-change figure |

## Shared-prefix RMA latent interventions (report Table 1)

Same drop as above. Every branch runs the online RMA policy up to the intervention; the script
checks that the prefix states are identical before switching the latent source to `online`
(keep estimating), `frozen` (last online estimate) or `true` (privileged mu(e)). 85 of 100 resets
reach the intervention, covering 9 training seeds; the summary is conditional on those resets.

    .venv/Scripts/python.exe scripts/report/evaluate_hopper_latent_switch.py --repo . --out results_motor_drop

| File | Content |
|---|---|
| `latent_switch_episodes.csv` | one row per (seed, reset, drop/control, latent source) |
| `latent_switch_seeds.csv` | training-seed means |
| `latent_switch_summary.csv` | means and paired contrasts (`online minus frozen`, ...) |

## Eight-condition stress grid (report Table 2)

Mass {0.65, 1.35} x friction {0.65, 1.35} x initial leg gain {0.65, 1.20}, other gains 1.0; leg
gain multiplied by 0.30 at action index 150; 5 matched resets per condition, policy and training
seed. Compares original DR with motor-drop-trained DR, seeds 1-10.

    .venv/Scripts/python.exe scripts/report/evaluate_motor_drop_grid.py --repo . --trained runs/motor_drop_training --out results_motor_drop/motor_drop_grid_10seed --seeds 1 2 3 4 5 6 7 8 9 10

| File | Content |
|---|---|
| `motor_drop_grid_10seed/episodes.csv` | one row per (seed, method, condition, reset) |
| `motor_drop_grid_10seed/seed_means.csv` | training-seed means over all conditions |
| `motor_drop_grid_10seed/condition_differences.csv` | motor-drop minus original DR, per condition |
| `motor_drop_grid_10seed/paired_summary.csv` | paired means and intervals over 10 seeds |

## Action-averaging ensembles (report appendix)

One fixed ensemble per recipe: the clipped actions of the ten policies are averaged, each policy
using its own observation normaliser. `motor_drop_ensemble/` evaluates the ensembles on the stress
grid; `motor_drop_ensemble_holdout/` evaluates members and ensembles on four further conditions
(mass, friction, initial leg gain, drop index, multiplier) with four resets each. These are
descriptive results for one ensemble each, without intervals.

    .venv/Scripts/python.exe scripts/report/evaluate_dr_ensemble.py --repo . --trained runs/motor_drop_training --out results_motor_drop/motor_drop_ensemble
    .venv/Scripts/python.exe scripts/report/validate_dr_ensemble.py --repo . --trained runs/motor_drop_training --out results_motor_drop/motor_drop_ensemble_holdout --method motor_drop
    .venv/Scripts/python.exe scripts/report/validate_dr_ensemble.py --repo . --trained runs/motor_drop_training --out results_motor_drop/motor_drop_ensemble_holdout --method baseline

| File | Content |
|---|---|
| `motor_drop_ensemble/episodes.csv`, `summary.csv` | ensembles on the stress grid; `drop_return_p10` is the empirical 10th percentile |
| `motor_drop_ensemble_holdout/<method>_episodes.csv` | members (`individual`) and ensemble on the four further conditions |
| `motor_drop_ensemble_holdout/<method>_summary.csv` | aggregate per policy type |
| `motor_drop_ensemble_holdout/<method>_by_case.csv` | aggregate per condition and policy type |

`<method>` is `motor_drop` (motor-drop-trained DR) or `baseline` (original DR).

## Oracle: true vs frozen parameters after the drop

The same two tests (nominal leg drop and the stress grid) for the ten wide-range Oracle
checkpoints. `true`: the Oracle observes the new gain from the first observation after the drop.
`frozen`: from the drop on, the e part of the observation is held at its pre-drop value. Both
branches and the no-drop control share the pre-drop trajectory (checked). Oracle-vs-DR and
Oracle-vs-RMA rows are Welch comparisons with the earlier DR / RMA episodes on the same resets.

    .venv/Scripts/python.exe scripts/report/evaluate_oracle_motor_drop.py --repo . --out results_motor_drop/oracle_motor_drop

| File | Content |
|---|---|
| `oracle_motor_drop/episodes.csv` | one row per (test, seed, condition, reset): true / frozen / control window return and survival |
| `oracle_motor_drop/seed_means.csv` | training-seed means |
| `oracle_motor_drop/summary.csv` | means, paired true-minus-frozen contrasts, Welch contrasts with DR and RMA |

## Actuator-drop headroom screen

Which single-actuator drop costs the policies anything? Nominal initial dynamics; at action index
150 the gain of one actuator (thigh, leg, foot) is set to 0.3, 0.1 or 0.0; 5 resets per training
seed on reset seeds reserved for the screen (1,590,000-1,590,004). For DR: drop minus matched
control. For Oracle: the same, plus true minus frozen (as above).

    .venv/Scripts/python.exe scripts/report/screen_motor_drop_headroom.py --repo . --out results_motor_drop/drop_screen

| File | Content |
|---|---|
| `drop_screen/episodes.csv` | one row per (method, seed, actuator, multiplier, reset) |
| `drop_screen/seed_means.csv` | training-seed means |
| `drop_screen/summary.csv` | per drop: DR and Oracle drop-minus-control effect, Oracle true-minus-frozen, paired intervals |

The screen selected two drops for the confirmatory test below (foot -> 0.3, thigh -> 0.0); the
screen's own numbers are exploratory.

## Training with random single-actuator drops

DR and Oracle retrained with the settings of their wide-range seed, plus scheduled drops: on about
half of resets one drop, actuator uniform over thigh / leg / foot, action index uniform on 50..140,
new gain = initial gain x U[0.2, 0.6]. Ten seeds each; each run ends with the 50-set static
evaluation (`static.csv`).

    PYTHON=.venv/Scripts/python.exe PARALLEL=10 bash scripts/report/run_actuator_drop.sh

(runs `scripts/report/train_hopper_actuator_drop.py` for every method and seed; output
`runs/actuator_drop_training/<method>/seed_<k>/`.)

## Confirmatory actuator-drop test

Static vs drop-trained DR and Oracle on foot 1.0 -> 0.3 and thigh 1.0 -> 0.0 at action index 150,
nominal initial dynamics, 10 new resets per training seed (1,690,000-1,690,009). Drop, matched
control, and for the Oracle the frozen-e branch. Recipe differences are paired over training seeds.

    .venv/Scripts/python.exe scripts/report/evaluate_actuator_drop.py --repo . --out results_motor_drop/actuator_drop

| File | Content |
|---|---|
| `actuator_drop/episodes.csv` | one row per (recipe, method, seed, drop, reset) |
| `actuator_drop/seed_means.csv` | training-seed means |
| `actuator_drop/summary.csv` | means and paired contrasts (drop-trained minus static, Oracle true minus frozen) |

## Feasibility of the post-drop dynamics

The same nine settings as the screen (and no change), but the gain is at its post-drop value from
the first step; 350-action episodes, 5 resets per seed (1,790,000-1,790,004), static and
drop-trained DR and Oracle. The drops that cost the policies hundreds of points in the screen (foot
at any level, leg -> 0, thigh -> 0) are the ones at which no policy group keeps hopping for 350
steps from the start (at most 8% of episodes per group).

    .venv/Scripts/python.exe scripts/report/evaluate_drop_feasibility.py --repo . --out results_motor_drop/drop_feasibility

| File | Content |
|---|---|
| `drop_feasibility/episodes.csv` | one row per (recipe, method, seed, setting, reset) |
| `drop_feasibility/seed_means.csv` | training-seed means |
| `drop_feasibility/summary.csv` | per setting and policy group: episode return, return over actions 150-349, survival, length |

## Figures

    .venv/Scripts/python.exe scripts/report/plot_hopper_report.py --repo . --abrupt-summary results_motor_drop/abrupt_change_summary.csv

writes `hopper_wide_returns.png`, `rma_paired_latents.png` and `hopper_abrupt_change.png` to
`report/report_plots/` (not tracked by git). The figures need Times New Roman.
