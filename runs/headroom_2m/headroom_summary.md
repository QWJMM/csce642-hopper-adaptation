# Headroom screen: Oracle vs DR under wider training ranges

Hopper-v5, DR and Oracle only. Each setting is evaluated on its OWN 50 parameter sets, drawn from its own training ranges (so the numbers of different settings are on different parameter sets). Cells: mean over seeds with a t 95% interval over seeds (each seed = mean over the parameter sets). Oracle − DR: Welch t 95% interval over seeds. Relative difference = (Oracle − DR) / DR, ratio of the seed-level means (point value only).

Default training ranges (regions are defined against these): gain_range = [0.3, 1.3], mass_range = [0.7, 1.3], friction_range = [0.5, 1.5].

## narrow

Not available: runs\headroom_2m\narrow\eval_params.json not found.

## wide_gain

Not available: runs\headroom_2m\wide_gain\eval_params.json not found.

## wide_gain_mass

Training / evaluation ranges: gain_range = [0.1, 1.5], mass_range = [0.5, 1.5], friction_range = [0.5, 1.5]. Seeds: DR [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], Oracle [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].

**All parameter sets** (50 of 50 parameter sets)

| Metric | DR | Oracle | Oracle − DR [Welch 95%] | (Oracle − DR) / DR | Seeds (DR / Oracle) |
|---|---|---|---|---|---|
| return | 653.0 [538.4, 767.5] | 787.4 [722.2, 852.7] | 134.5 [9.7, 259.2] | +0.206 | 10 / 10 |
| fall | 0.984 [0.966, 1.002] | 0.965 [0.940, 0.990] | -0.019 [-0.048, 0.010] | -0.019 | 10 / 10 |
| return_per_step | 2.627 [2.530, 2.725] | 2.820 [2.792, 2.848] | 0.193 [0.094, 0.292] | +0.073 | 10 / 10 |

**Parameter sets inside the default ranges** (8 of 50 parameter sets)

| Metric | DR | Oracle | Oracle − DR [Welch 95%] | (Oracle − DR) / DR | Seeds (DR / Oracle) |
|---|---|---|---|---|---|
| return | 750.0 [581.3, 918.7] | 1097.2 [832.1, 1362.2] | 347.2 [51.6, 642.7] | +0.463 | 10 / 10 |
| fall | 0.975 [0.937, 1.013] | 0.894 [0.782, 1.005] | -0.081 [-0.196, 0.033] | -0.083 | 10 / 10 |
| return_per_step | 2.716 [2.637, 2.794] | 2.848 [2.815, 2.881] | 0.132 [0.050, 0.214] | +0.049 | 10 / 10 |

**Parameter sets outside the default ranges** (42 of 50 parameter sets)

| Metric | DR | Oracle | Oracle − DR [Welch 95%] | (Oracle − DR) / DR | Seeds (DR / Oracle) |
|---|---|---|---|---|---|
| return | 634.5 [524.5, 744.4] | 728.4 [678.5, 778.4] | 94.0 [-21.8, 209.7] | +0.148 | 10 / 10 |
| fall | 0.986 [0.968, 1.003] | 0.979 [0.961, 0.996] | -0.007 [-0.030, 0.016] | -0.007 | 10 / 10 |
| return_per_step | 2.611 [2.508, 2.713] | 2.815 [2.784, 2.845] | 0.204 [0.100, 0.308] | +0.078 | 10 / 10 |

---

Screening only: 10 seeds per method and 2000000 training steps (total_steps in config.yaml; the main experiment used 2M), so the intervals are wide (with 3 seeds a t interval has 2 degrees of freedom). No multiple-comparison correction. The relative difference has no interval and is unstable when DR's mean is small (for the fall rate it is a ratio of rates).
