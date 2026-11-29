# Default range vs wide range: pairwise comparisons side by side

- Default range: Hopper-v5, gains [0.3, 1.3], mass [0.7, 1.3], friction [0.5, 1.5], 2M steps, target_kl = 0.02. Source: `results_replication\pairwise.csv` (seeds per method: 20).
- Wide range: Hopper-v5, gains [0.1, 1.5], mass [0.5, 1.5], friction [0.5, 1.5], 2M steps, target_kl = 0.02. Source: `results_wide\pairwise.csv` (seeds per method: 10).

**The two settings use different evaluation parameter sets** (50 sets each, drawn from the respective training ranges, so neither the parameter sets nor the ranges coincide; the mass range differs as well) **and different numbers of seeds** (default 20 vs wide 10 per method; with fewer seeds the wide-range intervals are wider). Both are seed-level differences of means over the 50 training-range sets of the respective setting, Welch t 95% intervals, computed by the same code. Significance: `+` / `−` = the interval excludes 0 on that side, `n.s.` = it contains 0. This file only reports agreement; it draws no conclusions. No multiple-comparison correction.

- Pairs not in `results_replication\pairwise.csv` (dr-nominal, rma-rma_const_z) were recomputed from the default-range runs (`runs/screen_hopper`, `runs/hmlp_frozen`) with the same code; the recomputation reproduces all 60 overlapping numbers of the file (max abs difference 5.7e-14).

| Pair | Metric | Default range diff [Welch 95%] | Default range n | Wide range diff [Welch 95%] | Wide range n | Direction same | Significance same |
|---|---|---|---|---|---|---|---|
| DR − Nominal | return | 428.4 [247.2, 609.5] | 20 | 181.4 [36.4, 326.4] | 10 | yes | yes |
| DR − Nominal | return_per_step | 0.105 [-0.019, 0.229] | 20 | 0.076 [-0.135, 0.287] | 10 | yes | yes |
| RMA − DR | return | 65.2 [-112.9, 243.2] | 20 | 81.6 [-41.9, 205.0] | 10 | yes | yes |
| RMA − DR | return_per_step | 0.147 [0.104, 0.190] | 20 | 0.177 [0.074, 0.280] | 10 | yes | yes |
| Oracle − DR | return | 95.0 [-85.8, 275.9] | 20 | 134.5 [9.737, 259.2] | 10 | yes | **no** (n.s. vs +) |
| Oracle − DR | return_per_step | 0.103 [0.047, 0.159] | 20 | 0.193 [0.094, 0.292] | 10 | yes | yes |
| Oracle − RMA | return | 29.9 [-66.8, 126.6] | 20 | 52.9 [-30.5, 136.3] | 10 | yes | yes |
| Oracle − RMA | return_per_step | -0.044 [-0.092, 0.004] | 20 | 0.016 [-0.035, 0.067] | 10 | **no** | yes |
| RMA − History-MLP (learned encoder) | return | 312.8 [238.8, 386.8] | 20 | 145.4 [77.9, 212.9] | 10 | yes | yes |
| RMA − History-MLP (learned encoder) | return_per_step | 0.102 [0.063, 0.141] | 20 | 0.063 [-0.009, 0.134] | 10 | yes | **no** (+ vs n.s.) |
| RMA − History-MLP (frozen encoder) | return | 214.7 [97.6, 331.8] | 20 | 15.9 [-108.5, 140.4] | 10 | yes | **no** (+ vs n.s.) |
| RMA − History-MLP (frozen encoder) | return_per_step | 0.184 [0.124, 0.245] | 20 | 0.114 [0.042, 0.185] | 10 | yes | yes |
| History-MLP (learned encoder) − DR | return | -247.6 [-419.0, -76.2] | 20 | -63.8 [-181.0, 53.3] | 10 | yes | **no** (− vs n.s.) |
| History-MLP (learned encoder) − DR | return_per_step | 0.045 [-0.004, 0.095] | 20 | 0.114 [0.006, 0.222] | 10 | yes | **no** (n.s. vs +) |
| History-MLP (frozen encoder) − DR | return | -149.6 [-340.7, 41.6] | 20 | 65.6 [-85.5, 216.7] | 10 | **no** | yes |
| History-MLP (frozen encoder) − DR | return_per_step | -0.037 [-0.104, 0.030] | 20 | 0.063 [-0.045, 0.171] | 10 | **no** | yes |
| History-MLP (frozen encoder) − History-MLP (learned encoder) | return | 98.1 [-7.689, 203.8] | 20 | 129.5 [11.3, 247.6] | 10 | yes | **no** (n.s. vs +) |
| History-MLP (frozen encoder) − History-MLP (learned encoder) | return_per_step | -0.083 [-0.147, -0.018] | 20 | -0.051 [-0.131, 0.029] | 10 | yes | **no** (− vs n.s.) |
| RMA (true z) − RMA | return | 72.3 [-28.7, 173.4] | 20 | 104.0 [-14.4, 222.4] | 10 | yes | yes |
| RMA (true z) − RMA | return_per_step | 0.021 [-0.013, 0.054] | 20 | 0.057 [-0.015, 0.128] | 10 | yes | yes |
| RMA − RMA (nominal z) | return | 367.2 [283.4, 451.1] | 20 | 119.0 [35.5, 202.4] | 10 | yes | yes |
| RMA − RMA (nominal z) | return_per_step | 0.049 [0.012, 0.086] | 20 | 0.028 [-0.040, 0.097] | 10 | yes | **no** (+ vs n.s.) |
| RMA (true z) − RMA (nominal z) | return | 439.6 [344.2, 535.0] | 20 | 223.0 [103.2, 342.7] | 10 | yes | yes |
| RMA (true z) − RMA (nominal z) | return_per_step | 0.070 [0.030, 0.109] | 20 | 0.085 [0.008, 0.163] | 10 | yes | yes |

Summary: 24 comparisons; direction differs in 3 (oracle-rma / return_per_step, hmlp_frozen-dr / return, hmlp_frozen-dr / return_per_step); Welch significance verdict differs in 8 (oracle-dr / return, rma-history_mlp / return_per_step, rma-hmlp_frozen / return, history_mlp-dr / return, history_mlp-dr / return_per_step, hmlp_frozen-history_mlp / return, hmlp_frozen-history_mlp / return_per_step, rma-rma_const_z / return_per_step).

Same-model pairs (RMA evaluation variants) also have a paired t interval (`+` / `−` / `n.s.`; n/a = no paired interval in that build):

| Pair | Metric | Default range paired | Wide range paired | Same |
|---|---|---|---|---|
| RMA (true z) − RMA | return | + | + | yes |
| RMA (true z) − RMA | return_per_step | + | + | yes |
| RMA − RMA (nominal z) | return | + | + | yes |
| RMA − RMA (nominal z) | return_per_step | + | n.s. | **no** |
| RMA (true z) − RMA (nominal z) | return | + | + | yes |
| RMA (true z) − RMA (nominal z) | return_per_step | + | + | yes |

## Normalized score (M − DR) / (Oracle − DR), side by side

Percentile bootstrap 95% intervals (see normalized_score*.md of each build). A ratio whose denominator is flagged unstable has an unreliable interval.

| Metric | Method | Default range | Wide range |
|---|---|---|---|
| return | History-MLP (learned encoder) | -2.605 [-32.693, 30.880] (denominator unstable) | -0.475 [-4.569, 0.165] |
| return | History-MLP (frozen encoder) | -1.573 [-21.960, 21.764] (denominator unstable) | 0.488 [-1.279, 1.534] |
| return | RMA | 0.686 [-2.763, 4.551] (denominator unstable) | 0.606 [-0.506, 1.291] |
| return | RMA (true z) | 1.447 [-5.055, 7.926] (denominator unstable) | 1.380 [0.513, 3.724] |
| return | RMA (nominal z) | -3.178 [-39.130, 37.339] (denominator unstable) | -0.278 [-3.879, 0.382] |
| return per step | History-MLP (learned encoder) | 0.439 [-0.015, 0.915] | 0.593 [0.172, 0.876] |
| return per step | History-MLP (frozen encoder) | -0.364 [-1.500, 0.212] | 0.327 [-0.210, 0.648] |
| return per step | RMA | 1.428 [1.003, 2.655] | 0.918 [0.664, 1.160] |
| return per step | RMA (true z) | 1.630 [1.145, 3.042] | 1.213 [0.920, 1.602] |
| return per step | RMA (nominal z) | 0.953 [0.566, 1.747] | 0.770 [0.425, 1.023] |

