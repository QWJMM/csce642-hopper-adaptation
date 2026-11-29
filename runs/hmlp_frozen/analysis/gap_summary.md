# Gap test summary: Hopper-v5 (auto-generated from eval CSVs)

## All parameter sets (IQM over seed x parameter-set cells)

            method  n_seeds  n_param_sets    iqm  ci_low  ci_high   mean  nominal_eval_mean
history_mlp_frozen       20            50 672.59  651.41   695.12 832.90            1501.78

## Per-seed mean returns

Mean over parameter sets in each condition (group sizes: min_gain<0.5: 23, min_gain>=0.5: 27); `nominal` = mean over nominal-parameter episodes.

            method  seed    all  min_gain<0.5  min_gain>=0.5  nominal
history_mlp_frozen     1  773.6         690.6          844.4   1254.9
history_mlp_frozen     2  915.6         710.9         1090.0   1857.6
history_mlp_frozen     3  839.2         731.0          931.4   2828.4
history_mlp_frozen     4  548.6         509.5          581.9    651.8
history_mlp_frozen     5  918.3         707.4         1097.9   1948.6
history_mlp_frozen     6  584.7         520.9          639.1   1309.0
history_mlp_frozen     7 1033.0         834.1         1202.4   2297.9
history_mlp_frozen     8 1013.7         827.0         1172.7   2104.9
history_mlp_frozen     9  922.3         769.1         1052.9   1813.6
history_mlp_frozen    10 1254.6        1034.4         1442.2   1545.8
history_mlp_frozen    11  925.1         732.7         1089.0   1334.2
history_mlp_frozen    12 1162.7         900.1         1386.5   1299.1
history_mlp_frozen    13  931.0         861.4          990.2   1699.1
history_mlp_frozen    14  449.4         391.3          498.9    661.2
history_mlp_frozen    15  558.7         461.4          641.6    865.6
history_mlp_frozen    16  735.0         604.5          846.2   1395.3
history_mlp_frozen    17  569.3         441.2          678.4    524.3
history_mlp_frozen    18  876.8         818.9          926.0   1503.6
history_mlp_frozen    19  701.8         608.5          781.4   1169.9
history_mlp_frozen    20  944.5         819.4         1051.1   1970.8

## Feasibility (best return over ALL methods and seeds < 500)

- infeasible parameter sets: **3 / 50**

Gain features of infeasible vs feasible sets:

      sets  n  min_gain_mean  min_gain_max  mean_gain_mean  mass_mean  friction_mean
infeasible  3           0.35          0.37            0.74       0.90           1.12
  feasible 47           0.57          1.14            0.81       0.99           1.01

Weakest actuator (argmin gain) among infeasible sets (n_total = all sets with that weakest joint):

weakest_actuator  n_infeasible  n_total
     thigh_joint             0       17
       leg_joint             0       16
      foot_joint             3       17

Infeasible sets:

 param_idx  best_return                   best_run  min_gain weakest_actuator_name  mean_gain  mass_scale  friction_scale
         3       422.12  history_mlp_frozen/seed_9      0.37            foot_joint       0.86        0.90            1.42
        10       346.68 history_mlp_frozen/seed_18      0.34            foot_joint       0.62        1.03            1.34
        34       397.93  history_mlp_frozen/seed_3      0.34            foot_joint       0.74        0.76            0.59

## Survival (max episode length 1000)

`length` = steps alive; `fall` = fraction of episodes ending before the time limit; `return_per_step` = return / length (reward rate while alive). Mean over seeds of seed-level means.

            method     condition  n_seeds  return  length  fall  return_per_step
history_mlp_frozen           all       20  832.90  297.02  0.97             2.72
history_mlp_frozen  min_gain<0.5       20  698.71  263.28  0.97             2.59
history_mlp_frozen min_gain>=0.5       20  947.21  325.75  0.96             2.82
history_mlp_frozen       nominal       20 1501.78  475.46  0.94             3.12

Per seed (all parameter sets):

            method  seed  return|all  length|all  fall|all  return_per_step|all
history_mlp_frozen     1      773.65      271.80      1.00                 2.75
history_mlp_frozen     2      915.62      323.00      0.99                 2.73
history_mlp_frozen     3      839.22      297.77      0.98                 2.71
history_mlp_frozen     4      548.57      214.95      1.00                 2.46
history_mlp_frozen     5      918.25      331.62      0.91                 2.63
history_mlp_frozen     6      584.75      200.48      1.00                 2.84
history_mlp_frozen     7     1032.97      363.83      1.00                 2.75
history_mlp_frozen     8     1013.66      352.13      0.99                 2.78
history_mlp_frozen     9      922.34      319.70      0.96                 2.76
history_mlp_frozen    10     1254.63      478.47      0.79                 2.57
history_mlp_frozen    11      925.13      313.61      0.99                 2.82
history_mlp_frozen    12     1162.73      405.68      0.90                 2.78
history_mlp_frozen    13      930.95      346.58      0.95                 2.61
history_mlp_frozen    14      449.40      154.91      1.00                 2.83
history_mlp_frozen    15      558.70      178.75      1.00                 2.96
history_mlp_frozen    16      735.04      245.87      0.98                 2.86
history_mlp_frozen    17      569.30      203.27      1.00                 2.67
history_mlp_frozen    18      876.77      314.24      1.00                 2.70
history_mlp_frozen    19      701.85      277.81      0.96                 2.54
history_mlp_frozen    20      944.51      345.88      0.95                 2.62

## Convergence (training curves, stochastic policy)

`slope_per_1M`: least-squares slope of the training episodic return over the last 20% of steps (return per 1M steps), t-interval over seeds. `tail_diff`: mean of the last 10% minus the 10% before it.

            method  n_seeds  final_return(last10%)  slope_per_1M  slope_t_lo  slope_t_hi  slope_rel_%_per_1M  seeds_slope>0  tail_diff(last10%-prev10%)  tail_t_lo  tail_t_hi
history_mlp_frozen       20                 835.29       -121.14     -286.13       43.84              -14.50              8                      -28.65     -61.98       4.68

## History ablation (return; paired t over seeds; from scripts/diagnose/history_ablation.py)

`normal - zero` > 0 means the policy benefits from its history; `normal - shuffled` > 0 means it reads the history (a mismatched history hurts).

            method metric        comparison  mean_diff  paired_t_lo  paired_t_hi  seeds_normal_better  n_seeds
history_mlp_frozen return     normal - zero      -4.37       -20.50        11.75                    5       10
history_mlp_frozen return normal - shuffled      -0.68       -29.29        27.92                    6       10

## Split by weakest actuator gain (threshold 0.5), IQM

Method rows: IQM with rliable CI. Difference row: IQM difference with paired bootstrap CI.

        group  n_param_sets                row  value  ci_low  ci_high   mean
 min_gain<0.5            23 history_mlp_frozen 569.34  545.86   594.11 698.71
min_gain>=0.5            27 history_mlp_frozen 781.71  746.67   820.11 947.21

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

