# Gap test summary: Hopper-v5 (auto-generated from eval CSVs)

## All parameter sets (IQM over seed x parameter-set cells)

 method  n_seeds  n_param_sets    iqm  ci_low  ci_high   mean  nominal_eval_mean
nominal       10            50 334.14  323.63   343.44 471.56            3285.75

## Per-seed mean returns

Mean over parameter sets in each condition (group sizes: min_gain<0.5: 32, min_gain>=0.5: 18); `nominal` = mean over nominal-parameter episodes.

 method  seed   all  min_gain<0.5  min_gain>=0.5  nominal
nominal     1 517.9         379.7          763.5   3143.9
nominal     2 719.9         476.2         1153.3   3515.4
nominal     3 394.4         289.7          580.5   3686.9
nominal     4 218.7          99.0          431.4   3831.8
nominal     5 612.4         497.2          817.2   2576.0
nominal     6 361.6         263.2          536.5   3517.1
nominal     7 402.4         330.5          530.4   2825.0
nominal     8 427.2         206.1          820.5   3563.3
nominal     9 626.2         351.9         1113.7   2758.0
nominal    10 434.9         353.9          579.0   3440.1

## Feasibility (best return over ALL methods and seeds < 500)

- infeasible parameter sets: **28 / 50**

Gain features of infeasible vs feasible sets:

      sets  n  min_gain_mean  min_gain_max  mean_gain_mean  mass_mean  friction_mean
infeasible 28           0.35          0.86            0.69       0.98           0.98
  feasible 22           0.59          1.27            0.96       0.96           1.07

Weakest actuator (argmin gain) among infeasible sets (n_total = all sets with that weakest joint):

weakest_actuator  n_infeasible  n_total
     thigh_joint             6       17
       leg_joint             9       16
      foot_joint            13       17

Infeasible sets:

 param_idx  best_return        best_run  min_gain weakest_actuator_name  mean_gain  mass_scale  friction_scale
         1       338.86  nominal/seed_1      0.16             leg_joint       0.64        0.77            1.26
         3       250.32  nominal/seed_1      0.20            foot_joint       0.88        0.83            1.42
         4       467.01  nominal/seed_6      0.64            foot_joint       1.01        0.96            1.48
         5       316.54  nominal/seed_7      0.11           thigh_joint       0.53        1.10            0.98
         8       348.47  nominal/seed_5      0.49            foot_joint       0.57        1.07            1.06
         9       336.92  nominal/seed_1      0.26            foot_joint       0.69        0.68            1.40
        10       239.34  nominal/seed_7      0.15            foot_joint       0.55        1.06            1.34
        13       316.29  nominal/seed_1      0.56            foot_joint       0.91        1.27            0.54
        18       355.38  nominal/seed_5      0.49             leg_joint       0.85        1.29            1.12
        19       342.80  nominal/seed_1      0.32            foot_joint       0.57        0.68            1.09
        21       334.79  nominal/seed_1      0.27            foot_joint       0.44        0.68            0.83
        22       363.73  nominal/seed_5      0.58            foot_joint       0.93        1.10            0.93
        23       455.65  nominal/seed_5      0.86            foot_joint       1.21        1.19            0.70
        24       336.35  nominal/seed_1      0.30           thigh_joint       0.58        1.45            0.76
        26       330.98  nominal/seed_1      0.12             leg_joint       0.54        0.72            0.66
        27       487.99  nominal/seed_5      0.81           thigh_joint       0.97        0.92            1.48
        28       467.21 nominal/seed_10      0.11             leg_joint       0.56        1.12            0.85
        31       318.25  nominal/seed_1      0.44            foot_joint       0.83        0.95            0.51
        32       382.13  nominal/seed_1      0.59           thigh_joint       0.73        0.95            0.95
        33       348.26  nominal/seed_2      0.15           thigh_joint       0.32        1.29            1.12
        34       253.93  nominal/seed_1      0.15            foot_joint       0.71        0.61            0.59
        36       383.86  nominal/seed_1      0.45            foot_joint       0.78        0.90            1.38
        40       404.80  nominal/seed_2      0.29             leg_joint       0.66        1.18            0.61
        42       333.55  nominal/seed_2      0.30             leg_joint       0.72        0.85            0.72
        43       478.31  nominal/seed_6      0.51             leg_joint       0.55        0.67            1.22
        44       346.48  nominal/seed_1      0.24             leg_joint       0.57        1.06            0.92
        45       325.58  nominal/seed_1      0.14             leg_joint       0.51        1.32            1.05
        48       321.35  nominal/seed_1      0.16           thigh_joint       0.59        0.88            0.52

## Survival (max episode length 1000)

`length` = steps alive; `fall` = fraction of episodes ending before the time limit; `return_per_step` = return / length (reward rate while alive). Mean over seeds of seed-level means.

 method     condition  n_seeds  return  length  fall  return_per_step
nominal           all       10  471.56  159.54  0.98             2.55
nominal  min_gain<0.5       10  324.74  122.08  0.99             2.35
nominal min_gain>=0.5       10  732.58  226.13  0.96             2.90
nominal       nominal       10 3285.75  899.73  0.26             3.68

Per seed (all parameter sets):

 method  seed  return|all  length|all  fall|all  return_per_step|all
nominal     1      517.87      191.74      0.99                 2.51
nominal     2      719.93      220.73      0.93                 2.81
nominal     3      394.42      133.71      1.00                 2.56
nominal     4      218.67       83.43      1.00                 1.88
nominal     5      612.39      194.20      0.97                 2.78
nominal     6      361.57      133.00      0.99                 2.44
nominal     7      402.44      142.76      1.00                 2.69
nominal     8      427.24      145.79      0.97                 2.41
nominal     9      626.16      195.03      0.97                 2.79
nominal    10      434.95      154.97      0.98                 2.63

## Convergence (training curves, stochastic policy)

`slope_per_1M`: least-squares slope of the training episodic return over the last 20% of steps (return per 1M steps), t-interval over seeds. `tail_diff`: mean of the last 10% minus the 10% before it.

 method  n_seeds  final_return(last10%)  slope_per_1M  slope_t_lo  slope_t_hi  slope_rel_%_per_1M  seeds_slope>0  tail_diff(last10%-prev10%)  tail_t_lo  tail_t_hi
nominal       10                2951.19        415.20      -12.07      842.47               14.07              8                       76.97      -7.40     161.34

## Split by weakest actuator gain (threshold 0.5), IQM

Method rows: IQM with rliable CI. Difference row: IQM difference with paired bootstrap CI.

        group  n_param_sets     row  value  ci_low  ci_high   mean
 min_gain<0.5            32 nominal 277.20  264.61   288.09 324.74
min_gain>=0.5            18 nominal 441.55  422.19   467.63 732.58

### How the intervals differ

- **rliable IQM CI (per method)**: stratified bootstrap -- resamples *seeds within each parameter
  set*; parameter sets are fixed. Measures seed variability of the IQM only. Zero width with 1 seed.
- **Paired bootstrap CI of IQM(M5) - IQM(M1)** (decision rule): resamples seeds independently per
  method AND parameter sets jointly for both methods (both were evaluated on the same sets). Its
  width reflects seed variability *and* which parameter sets happened to be drawn. With few seeds
  and 50 sets, the 50 sets can make it look narrow even when seeds disagree strongly.
- **Seed-level CIs** (per_seed / seed_level_diff): each seed is first averaged over parameter sets,
  so the unit of analysis is the training seed (n = number of seeds). Bootstrap resamples seeds
  within each method; the Welch t-interval assumes approximately normal seed means with unequal
  variances. These answer "would a new training seed show the same gap?" and are usually the
  widest; they are the most honest summary when seeds differ a lot.
- **Small-n caveat**: with very few seeds the percentile bootstrap is too narrow (with n = 2 a
  resample can only take 3 distinct means). Below roughly 5-10 seeds per method, prefer the Welch
  t-interval; the two should roughly agree once n is larger.

