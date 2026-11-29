# Headroom screen: Oracle vs DR under wider training ranges

Hopper-v5, DR and Oracle only. Each setting is evaluated on its OWN 50 parameter sets, drawn from its own training ranges (so the numbers of different settings are on different parameter sets). Cells: mean over seeds with a t 95% interval over seeds (each seed = mean over the parameter sets). Oracle − DR: Welch t 95% interval over seeds. Relative difference = (Oracle − DR) / DR, ratio of the seed-level means (point value only).

Default training ranges (regions are defined against these): gain_range = [0.3, 1.3], mass_range = [0.7, 1.3], friction_range = [0.5, 1.5].

## narrow

Training / evaluation ranges: gain_range = [0.3, 1.3], mass_range = [0.7, 1.3], friction_range = [0.5, 1.5]. Seeds: DR [1, 2, 3], Oracle [1, 2, 3].

**All parameter sets** (50 of 50 parameter sets)

| Metric | DR | Oracle | Oracle − DR [Welch 95%] | (Oracle − DR) / DR | Seeds (DR / Oracle) |
|---|---|---|---|---|---|
| return | 778.3 [284.0, 1272.6] | 1033.6 [638.3, 1428.8] | 255.3 [-161.0, 671.6] | +0.328 | 3 / 3 |
| fall | 0.977 [0.897, 1.057] | 0.867 [0.655, 1.078] | -0.110 [-0.295, 0.075] | -0.113 | 3 / 3 |
| return_per_step | 2.630 [2.572, 2.687] | 2.707 [2.321, 3.093] | 0.077 [-0.298, 0.452] | +0.029 | 3 / 3 |

## wide_gain

Training / evaluation ranges: gain_range = [0.1, 1.5], mass_range = [0.7, 1.3], friction_range = [0.5, 1.5]. Seeds: DR [1, 2, 3], Oracle [1, 2, 3].

**All parameter sets** (50 of 50 parameter sets)

| Metric | DR | Oracle | Oracle − DR [Welch 95%] | (Oracle − DR) / DR | Seeds (DR / Oracle) |
|---|---|---|---|---|---|
| return | 591.0 [207.5, 974.4] | 787.4 [410.6, 1164.2] | 196.4 [-150.5, 543.4] | +0.332 | 3 / 3 |
| fall | 0.993 [0.965, 1.022] | 0.930 [0.727, 1.133] | -0.063 [-0.261, 0.135] | -0.064 | 3 / 3 |
| return_per_step | 2.690 [2.437, 2.942] | 2.679 [2.458, 2.901] | -0.010 [-0.228, 0.208] | -0.004 | 3 / 3 |

**Parameter sets inside the default ranges** (14 of 50 parameter sets)

| Metric | DR | Oracle | Oracle − DR [Welch 95%] | (Oracle − DR) / DR | Seeds (DR / Oracle) |
|---|---|---|---|---|---|
| return | 597.6 [213.8, 981.5] | 953.5 [339.0, 1568.0] | 355.9 [-149.4, 861.1] | +0.595 | 3 / 3 |
| fall | 1.000 [1.000, 1.000] | 0.881 [0.512, 1.250] | -0.119 [-0.488, 0.250] | -0.119 | 3 / 3 |
| return_per_step | 2.745 [2.479, 3.011] | 2.731 [2.607, 2.854] | -0.015 [-0.239, 0.210] | -0.005 | 3 / 3 |

**Parameter sets outside the default ranges** (36 of 50 parameter sets)

| Metric | DR | Oracle | Oracle − DR [Welch 95%] | (Oracle − DR) / DR | Seeds (DR / Oracle) |
|---|---|---|---|---|---|
| return | 588.4 [143.2, 1033.5] | 722.8 [437.7, 1007.9] | 134.4 [-231.5, 500.4] | +0.229 | 3 / 3 |
| fall | 0.991 [0.951, 1.031] | 0.949 [0.810, 1.089] | -0.042 [-0.169, 0.086] | -0.042 | 3 / 3 |
| return_per_step | 2.668 [2.406, 2.930] | 2.659 [2.399, 2.920] | -0.009 [-0.247, 0.230] | -0.003 | 3 / 3 |

## wide_gain_mass

Training / evaluation ranges: gain_range = [0.1, 1.5], mass_range = [0.5, 1.5], friction_range = [0.5, 1.5]. Seeds: DR [1, 2, 3], Oracle [1, 2, 3].

**All parameter sets** (50 of 50 parameter sets)

| Metric | DR | Oracle | Oracle − DR [Welch 95%] | (Oracle − DR) / DR | Seeds (DR / Oracle) |
|---|---|---|---|---|---|
| return | 395.4 [232.1, 558.7] | 658.4 [508.9, 807.8] | 263.0 [119.7, 406.2] | +0.665 | 3 / 3 |
| fall | 1.000 [1.000, 1.000] | 0.993 [0.965, 1.022] | -0.007 [-0.035, 0.022] | -0.007 | 3 / 3 |
| return_per_step | 2.600 [2.345, 2.856] | 2.754 [2.329, 3.179] | 0.154 [-0.196, 0.504] | +0.059 | 3 / 3 |

**Parameter sets inside the default ranges** (8 of 50 parameter sets)

| Metric | DR | Oracle | Oracle − DR [Welch 95%] | (Oracle − DR) / DR | Seeds (DR / Oracle) |
|---|---|---|---|---|---|
| return | 396.8 [241.2, 552.3] | 836.1 [254.9, 1417.3] | 439.3 [-95.8, 974.5] | +1.107 | 3 / 3 |
| fall | 1.000 [1.000, 1.000] | 0.958 [0.779, 1.138] | -0.042 [-0.221, 0.138] | -0.042 | 3 / 3 |
| return_per_step | 2.599 [2.303, 2.895] | 2.758 [2.266, 3.250] | 0.159 [-0.246, 0.564] | +0.061 | 3 / 3 |

**Parameter sets outside the default ranges** (42 of 50 parameter sets)

| Metric | DR | Oracle | Oracle − DR [Welch 95%] | (Oracle − DR) / DR | Seeds (DR / Oracle) |
|---|---|---|---|---|---|
| return | 395.2 [230.4, 560.0] | 624.5 [547.2, 701.9] | 229.4 [90.3, 368.4] | +0.580 | 3 / 3 |
| fall | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | +0.000 | 3 / 3 |
| return_per_step | 2.600 [2.351, 2.850] | 2.753 [2.339, 3.168] | 0.153 [-0.189, 0.494] | +0.059 | 3 / 3 |

---

Screening only: 3 seeds per method and 500000 training steps (total_steps in config.yaml; the main experiment used 2M), so the intervals are wide (with 3 seeds a t interval has 2 degrees of freedom). No multiple-comparison correction. The relative difference has no interval and is unstable when DR's mean is small (for the fall rate it is a ratio of rates).
