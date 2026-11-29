# Gap test summary: Hopper-v5 (auto-generated from eval CSVs)

## All parameter sets (IQM over seed x parameter-set cells)

method  n_seeds  n_param_sets    iqm  ci_low  ci_high    mean  nominal_eval_mean
    dr        3            50 637.89  605.55   676.32  778.26            1441.35
oracle        3            50 748.54  706.15   799.70 1033.57            2144.42

## Decision: IQM(oracle) - IQM(dr), paired bootstrap

- difference: 110.65  (paired bootstrap 95% CI [-70.21, 351.03])
- difference relative to |IQM(dr)|: 0.173  (reported only; not part of the rule)
- seeds per method (min): 3
- decision: NO DECISION: fewer than 5 seeds per method

## Per-seed mean returns

Mean over parameter sets in each condition (group sizes: min_gain<0.5: 23, min_gain>=0.5: 27); `nominal` = mean over nominal-parameter episodes.

method  seed    all  min_gain<0.5  min_gain>=0.5  nominal
    dr     1  600.3         532.4          658.1   1216.6
    dr     2  741.4         645.9          822.8   1587.9
    dr     3  993.1         715.5         1229.5   1519.5
oracle     1  893.3         663.2         1089.2   2409.7
oracle     2 1001.0         880.9         1103.3    934.7
oracle     3 1206.4         741.3         1602.7   3088.9

## Failed seeds (seed mean over all parameter sets < 0.5 x median of dr seed means = 370.7)

method  n_seeds  n_failed failed_seeds
    dr        3         0            -
oracle        3         0            -

## Seed-level difference: mean(oracle) - mean(dr)

Unit = one training seed's mean return. `boot_*`: percentile bootstrap over seeds; `t_*`: Welch t-interval (NaN with < 2 seeds).

> **n = 3 < 5 seeds per method: use the Welch t-interval (`t_lo`, `t_hi`).** With so few seeds the percentile bootstrap is far too narrow and can exclude 0 even for an A/A comparison; do not use `boot_*` for conclusions.

    condition   diff  boot_lo  boot_hi     t_lo    t_hi  n_treatment  n_control preferred_ci
          all 255.30    19.97   490.64  -161.00  671.61            3          3      welch_t
 min_gain<0.5 130.55     8.77   264.17  -102.96  364.05            3          3      welch_t
min_gain>=0.5 361.58     4.67   723.20  -303.30 1026.46            3          3      welch_t
      nominal 703.07  -506.68  1645.85 -1921.57 3327.71            3          3      welch_t

## Feasibility (best return over ALL methods and seeds < 500)

- infeasible parameter sets: **6 / 50**

Gain features of infeasible vs feasible sets:

      sets  n  min_gain_mean  min_gain_max  mean_gain_mean  mass_mean  friction_mean
infeasible  6           0.61          1.11            0.88       0.92           1.29
  feasible 44           0.55          1.14            0.80       0.99           0.98

Weakest actuator (argmin gain) among infeasible sets (n_total = all sets with that weakest joint):

weakest_actuator  n_infeasible  n_total
     thigh_joint             1       17
       leg_joint             1       16
      foot_joint             4       17

Infeasible sets:

 param_idx  best_return      best_run  min_gain weakest_actuator_name  mean_gain  mass_scale  friction_scale
         3       413.13 oracle/seed_1      0.37            foot_joint       0.86        0.90            1.42
         4       424.43 oracle/seed_2      0.69            foot_joint       0.95        0.97            1.48
        10       340.04     dr/seed_3      0.34            foot_joint       0.62        1.03            1.34
        27       439.28 oracle/seed_2      0.81           thigh_joint       0.92        0.95            1.48
        34       398.59 oracle/seed_3      0.34            foot_joint       0.74        0.76            0.59
        41       479.34 oracle/seed_2      1.11             leg_joint       1.20        0.92            1.41

## Survival (max episode length 1000)

`length` = steps alive; `fall` = fraction of episodes ending before the time limit; `return_per_step` = return / length (reward rate while alive). Mean over seeds of seed-level means.

method     condition  n_seeds  return  length  fall  return_per_step
    dr           all        3  778.26  285.99  0.98             2.63
    dr  min_gain<0.5        3  631.28  242.29  0.99             2.54
    dr min_gain>=0.5        3  903.47  323.21  0.96             2.71
    dr       nominal        3 1441.35  473.40  1.00             3.04
oracle           all        3 1033.57  375.25  0.87             2.71
oracle  min_gain<0.5        3  761.82  296.72  0.93             2.58
oracle min_gain>=0.5        3 1265.05  442.14  0.81             2.81
oracle       nominal        3 2144.42  680.67  0.67             3.16

Per seed (all parameter sets):

method  seed  return|all  length|all  fall|all  return_per_step|all
    dr     1      600.27      219.37      1.00                 2.65
    dr     2      741.44      271.36      0.99                 2.64
    dr     3      993.08      367.23      0.94                 2.60
oracle     1      893.25      335.73      0.95                 2.54
oracle     2     1001.02      368.52      0.87                 2.84
oracle     3     1206.43      421.49      0.78                 2.74

Seed-level difference oracle - dr (Welch t):

> **n = 3 < 5 seeds per method: use the Welch t-interval (`t_lo`, `t_hi`).** With so few seeds the percentile bootstrap is far too narrow and can exclude 0 even for an A/A comparison; do not use `boot_*` for conclusions.

    condition          metric   diff     t_lo    t_hi  n_treatment  n_control
          all          return 255.30  -161.00  671.61            3          3
          all          length  89.26   -64.40  242.92            3          3
          all            fall  -0.11    -0.29    0.07            3          3
          all return_per_step   0.08    -0.30    0.45            3          3
 min_gain<0.5          return 130.55  -102.96  364.05            3          3
 min_gain<0.5          length  54.43   -32.28  141.13            3          3
 min_gain<0.5            fall  -0.07    -0.22    0.09            3          3
 min_gain<0.5 return_per_step   0.04    -0.24    0.32            3          3
min_gain>=0.5          return 361.58  -303.30 1026.46            3          3
min_gain>=0.5          length 118.93  -109.46  347.32            3          3
min_gain>=0.5            fall  -0.15    -0.43    0.13            3          3
min_gain>=0.5 return_per_step   0.11    -0.35    0.56            3          3
      nominal          return 703.07 -1921.57 3327.71            3          3
      nominal          length 207.27  -622.44 1036.97            3          3
      nominal            fall  -0.33    -1.21    0.54            3          3
      nominal return_per_step   0.12    -0.05    0.29            3          3

Reading: a large `length` gain with an unchanged `return_per_step` means the advantage comes from falling less; an unchanged `length` with a higher `return_per_step` means running faster while alive.

## Convergence (training curves, stochastic policy)

`slope_per_1M`: least-squares slope of the training episodic return over the last 20% of steps (return per 1M steps), t-interval over seeds. `tail_diff`: mean of the last 10% minus the 10% before it.

method  n_seeds  final_return(last10%)  slope_per_1M  slope_t_lo  slope_t_hi  slope_rel_%_per_1M  seeds_slope>0  tail_diff(last10%-prev10%)  tail_t_lo  tail_t_hi
    dr        3                 876.58        998.03    -2263.13     4259.19              113.86              2                       25.37    -237.51     288.25
oracle        3                 893.11        -33.26    -4639.71     4573.20               -3.72              1                       10.29    -221.58     242.16

## Split by weakest actuator gain (threshold 0.5), IQM

Method rows: IQM with rliable CI. Difference row: IQM difference with paired bootstrap CI.

        group  n_param_sets       row  value  ci_low  ci_high    mean
 min_gain<0.5            23        dr 561.63  532.32   588.95  631.28
 min_gain<0.5            23    oracle 628.33  593.24   670.40  761.82
 min_gain<0.5            23 oracle-dr  66.71  -67.64   226.02     NaN
min_gain>=0.5            27        dr 764.45  696.84   845.62  903.47
min_gain>=0.5            27    oracle 980.38  866.63  1146.23 1265.05
min_gain>=0.5            27 oracle-dr 215.93 -138.80   799.72     NaN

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

