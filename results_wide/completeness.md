# Completeness check: `runs/headroom_2m/wide_gain_mass`

Result: **PASS** -- 60 / 60 runs complete; 0 cross-run inconsistencies.

Evaluation set: 50 parameter sets, ranges gain_range = [0.1, 1.5], mass_range = [0.5, 1.5], friction_range = [0.5, 1.5], eval seed 20260923.

| Method | Complete runs |
|---|---|
| nominal | 10 / 10 |
| dr | 10 / 10 |
| oracle | 10 / 10 |
| rma | 10 / 10 |
| history_mlp | 10 / 10 |
| history_mlp_frozen | 10 / 10 |

Checks per run: model.pt present; progress.csv reaches total_steps (within one rollout) -- RMA: phase 1 reaches phase1_env_steps and progress_phase2.csv reaches phase2_env_steps; eval_train_range*.csv covers every param_idx with episodes_per_param episodes (RMA: also _true_z / _const_z) and is not older than model.pt; eval_nominal*.csv present; config ranges equal eval_params.json. Across runs: env_id, total_steps, num_envs, num_steps, target_kl, eval seed / n_params / episodes_per_param identical.

