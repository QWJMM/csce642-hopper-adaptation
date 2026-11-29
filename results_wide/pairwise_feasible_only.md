# Sensitivity: pairwise comparisons without the infeasible parameter sets

Rule (scripts/analyze_gap.py, `--feasible-threshold 500`): a parameter set is infeasible if the best seed-level return (mean of its 2 deterministic episodes) of ANY method and seed is below 500. Determined with all methods (Nominal, DR, Oracle, History-MLP (learned encoder), History-MLP (frozen encoder), RMA, RMA (true z), RMA (nominal z)) from `runs\headroom_2m\wide_gain_mass\analysis_full\feasibility.csv`, and re-derived here from the eval CSVs (identical). Counting only the separately trained models (without the evaluation variants RMA (true z) / RMA (nominal z)) gives the same sets.

**Infeasible: 8 / 50 sets** -- param_idx [1, 3, 9, 19, 21, 26, 34, 44]. They are removed for every method; the remaining 42 sets are used below (seed-level means over these sets).

| param_idx | best_return | best_run | min_gain | weakest_actuator_name | mean_gain | mass_scale | friction_scale |
|---|---|---|---|---|---|---|---|
| 1 | 441.7 | oracle/seed_8 | 0.158 | leg_joint | 0.642 | 0.768 | 1.259 |
| 3 | 381.8 | oracle/seed_2 | 0.204 | foot_joint | 0.885 | 0.828 | 1.423 |
| 9 | 344.4 | rma_true_z/seed_1 | 0.264 | foot_joint | 0.688 | 0.677 | 1.404 |
| 19 | 493.1 | oracle/seed_8 | 0.317 | foot_joint | 0.57 | 0.68 | 1.087 |
| 21 | 461.2 | oracle/seed_3 | 0.274 | foot_joint | 0.437 | 0.685 | 0.825 |
| 26 | 384.9 | rma/seed_3 | 0.121 | leg_joint | 0.537 | 0.724 | 0.659 |
| 34 | 391.4 | rma_true_z/seed_5 | 0.153 | foot_joint | 0.713 | 0.608 | 0.592 |
| 44 | 499.3 | rma_true_z/seed_4 | 0.24 | leg_joint | 0.567 | 1.064 | 0.919 |

Sets whose best return lies within ±10% of 500 (the verdict depends on single runs):

| param_idx | best_return | best_run | infeasible |
|---|---|---|---|
| 19 | 493.1 | oracle/seed_8 | True |
| 21 | 461.2 | oracle/seed_3 | True |
| 27 | 539.8 | rma_true_z/seed_6 | False |
| 44 | 499.3 | rma_true_z/seed_4 | True |
| 45 | 515.9 | rma/seed_10 | False |

## Feasible sets only

`welch_*`: Welch t 95% interval over seeds; `paired_*`: paired t interval for the same-model RMA pairs.

| pair | metric | diff | welch_lo | welch_hi | n_a | n_b | paired_lo | paired_hi |
|---|---|---|---|---|---|---|---|---|
| DR − Nominal | return | 198.4 | 30.4 | 366.5 | 10 | 10 |  |  |
| DR − Nominal | return_per_step | 0.056 | -0.147 | 0.258 | 10 | 10 |  |  |
| RMA − DR | return | 92.1 | -53.7 | 237.9 | 10 | 10 |  |  |
| RMA − DR | return_per_step | 0.217 | 0.102 | 0.332 | 10 | 10 |  |  |
| Oracle − DR | return | 154.0 | 6.311 | 301.8 | 10 | 10 |  |  |
| Oracle − DR | return_per_step | 0.240 | 0.131 | 0.350 | 10 | 10 |  |  |
| Oracle − RMA | return | 61.9 | -37.4 | 161.3 | 10 | 10 |  |  |
| Oracle − RMA | return_per_step | 0.023 | -0.036 | 0.082 | 10 | 10 |  |  |
| RMA − History-MLP (learned encoder) | return | 167.1 | 87.5 | 246.7 | 10 | 10 |  |  |
| RMA − History-MLP (learned encoder) | return_per_step | 0.088 | 0.003 | 0.172 | 10 | 10 |  |  |
| RMA − History-MLP (frozen encoder) | return | 15.1 | -132.2 | 162.4 | 10 | 10 |  |  |
| RMA − History-MLP (frozen encoder) | return_per_step | 0.153 | 0.070 | 0.237 | 10 | 10 |  |  |
| History-MLP (learned encoder) − DR | return | -75.0 | -213.2 | 63.2 | 10 | 10 |  |  |
| History-MLP (learned encoder) − DR | return_per_step | 0.130 | 0.008 | 0.251 | 10 | 10 |  |  |
| History-MLP (frozen encoder) − DR | return | 77.0 | -101.7 | 255.7 | 10 | 10 |  |  |
| History-MLP (frozen encoder) − DR | return_per_step | 0.064 | -0.057 | 0.185 | 10 | 10 |  |  |
| History-MLP (frozen encoder) − History-MLP (learned encoder) | return | 152.0 | 12.1 | 291.8 | 10 | 10 |  |  |
| History-MLP (frozen encoder) − History-MLP (learned encoder) | return_per_step | -0.066 | -0.160 | 0.029 | 10 | 10 |  |  |
| RMA (true z) − RMA | return | 124.2 | -15.9 | 264.3 | 10 | 10 | 46.7 | 201.6 |
| RMA (true z) − RMA | return_per_step | 0.069 | -0.014 | 0.152 | 10 | 10 | 0.013 | 0.125 |
| RMA − RMA (nominal z) | return | 130.4 | 30.8 | 230.0 | 10 | 10 | 61.4 | 199.4 |
| RMA − RMA (nominal z) | return_per_step | 0.055 | -0.025 | 0.136 | 10 | 10 | 0.012 | 0.099 |
| RMA (true z) − RMA (nominal z) | return | 254.6 | 112.3 | 396.8 | 10 | 10 | 166.6 | 342.5 |
| RMA (true z) − RMA (nominal z) | return_per_step | 0.124 | 0.034 | 0.214 | 10 | 10 | 0.074 | 0.175 |

24 intervals; **no multiple-comparison correction**.

## All 50 sets vs feasible sets only

Same pairs, side by side (`+` / `−` = interval excludes 0 on that side, `n.s.` = contains 0). Reported only; no conclusions are drawn here.

| Pair | Metric | All sets diff [Welch 95%] | All sets n | Feasible only diff [Welch 95%] | Feasible only n | Direction same | Significance same |
|---|---|---|---|---|---|---|---|
| DR − Nominal | return | 181.4 [36.4, 326.4] | 10 | 198.4 [30.4, 366.5] | 10 | yes | yes |
| DR − Nominal | return_per_step | 0.076 [-0.135, 0.287] | 10 | 0.056 [-0.147, 0.258] | 10 | yes | yes |
| RMA − DR | return | 81.6 [-41.9, 205.0] | 10 | 92.1 [-53.7, 237.9] | 10 | yes | yes |
| RMA − DR | return_per_step | 0.177 [0.074, 0.280] | 10 | 0.217 [0.102, 0.332] | 10 | yes | yes |
| Oracle − DR | return | 134.5 [9.737, 259.2] | 10 | 154.0 [6.311, 301.8] | 10 | yes | yes |
| Oracle − DR | return_per_step | 0.193 [0.094, 0.292] | 10 | 0.240 [0.131, 0.350] | 10 | yes | yes |
| Oracle − RMA | return | 52.9 [-30.5, 136.3] | 10 | 61.9 [-37.4, 161.3] | 10 | yes | yes |
| Oracle − RMA | return_per_step | 0.016 [-0.035, 0.067] | 10 | 0.023 [-0.036, 0.082] | 10 | yes | yes |
| RMA − History-MLP (learned encoder) | return | 145.4 [77.9, 212.9] | 10 | 167.1 [87.5, 246.7] | 10 | yes | yes |
| RMA − History-MLP (learned encoder) | return_per_step | 0.063 [-0.009, 0.134] | 10 | 0.088 [0.003, 0.172] | 10 | yes | **no** (n.s. vs +) |
| RMA − History-MLP (frozen encoder) | return | 15.9 [-108.5, 140.4] | 10 | 15.1 [-132.2, 162.4] | 10 | yes | yes |
| RMA − History-MLP (frozen encoder) | return_per_step | 0.114 [0.042, 0.185] | 10 | 0.153 [0.070, 0.237] | 10 | yes | yes |
| History-MLP (learned encoder) − DR | return | -63.8 [-181.0, 53.3] | 10 | -75.0 [-213.2, 63.2] | 10 | yes | yes |
| History-MLP (learned encoder) − DR | return_per_step | 0.114 [0.006, 0.222] | 10 | 0.130 [0.008, 0.251] | 10 | yes | yes |
| History-MLP (frozen encoder) − DR | return | 65.6 [-85.5, 216.7] | 10 | 77.0 [-101.7, 255.7] | 10 | yes | yes |
| History-MLP (frozen encoder) − DR | return_per_step | 0.063 [-0.045, 0.171] | 10 | 0.064 [-0.057, 0.185] | 10 | yes | yes |
| History-MLP (frozen encoder) − History-MLP (learned encoder) | return | 129.5 [11.3, 247.6] | 10 | 152.0 [12.1, 291.8] | 10 | yes | yes |
| History-MLP (frozen encoder) − History-MLP (learned encoder) | return_per_step | -0.051 [-0.131, 0.029] | 10 | -0.066 [-0.160, 0.029] | 10 | yes | yes |
| RMA (true z) − RMA | return | 104.0 [-14.4, 222.4] | 10 | 124.2 [-15.9, 264.3] | 10 | yes | yes |
| RMA (true z) − RMA | return_per_step | 0.057 [-0.015, 0.128] | 10 | 0.069 [-0.014, 0.152] | 10 | yes | yes |
| RMA − RMA (nominal z) | return | 119.0 [35.5, 202.4] | 10 | 130.4 [30.8, 230.0] | 10 | yes | yes |
| RMA − RMA (nominal z) | return_per_step | 0.028 [-0.040, 0.097] | 10 | 0.055 [-0.025, 0.136] | 10 | yes | yes |
| RMA (true z) − RMA (nominal z) | return | 223.0 [103.2, 342.7] | 10 | 254.6 [112.3, 396.8] | 10 | yes | yes |
| RMA (true z) − RMA (nominal z) | return_per_step | 0.085 [0.008, 0.163] | 10 | 0.124 [0.034, 0.214] | 10 | yes | yes |

Summary: 24 comparisons; direction differs in 0; Welch significance verdict differs in 1 (rma-history_mlp / return_per_step).

Same-model pairs (RMA evaluation variants) also have a paired t interval (`+` / `−` / `n.s.`; n/a = no paired interval in that build):

| Pair | Metric | All sets paired | Feasible only paired | Same |
|---|---|---|---|---|
| RMA (true z) − RMA | return | + | + | yes |
| RMA (true z) − RMA | return_per_step | + | + | yes |
| RMA − RMA (nominal z) | return | + | + | yes |
| RMA − RMA (nominal z) | return_per_step | n.s. | + | **no** |
| RMA (true z) − RMA (nominal z) | return | + | + | yes |
| RMA (true z) − RMA (nominal z) | return_per_step | + | + | yes |

