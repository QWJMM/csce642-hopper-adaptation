# Gap test summary: Hopper-v5 (auto-generated from eval CSVs)

## All parameter sets (IQM over seed x parameter-set cells)

method  n_seeds  n_param_sets    iqm  ci_low  ci_high   mean  nominal_eval_mean
    dr        3            50 351.56  335.57   367.99 395.42             533.43
oracle        3            50 569.30  531.47   607.42 658.37            1265.61

## Decision: IQM(oracle) - IQM(dr), paired bootstrap

- difference: 217.74  (paired bootstrap 95% CI [114.58, 342.77])
- difference relative to |IQM(dr)|: 0.619  (reported only; not part of the rule)
- seeds per method (min): 3
- decision: NO DECISION: fewer than 5 seeds per method

## Per-seed mean returns

Mean over parameter sets in each condition (group sizes: min_gain<0.5: 32, min_gain>=0.5: 18); `nominal` = mean over nominal-parameter episodes.

method  seed   all  min_gain<0.5  min_gain>=0.5  nominal
    dr     1 440.6         413.8          488.3    276.5
    dr     2 425.6         379.4          507.8    940.8
    dr     3 320.0         294.7          365.0    383.0
oracle     1 678.5         584.1          846.4   1024.5
oracle     2 590.7         566.6          633.6   1715.1
oracle     3 705.9         587.9          915.6   1057.2

## Failed seeds (seed mean over all parameter sets < 0.5 x median of dr seed means = 212.8)

method  n_seeds  n_failed failed_seeds
    dr        3         0            -
oracle        3         0            -

## Seed-level difference: mean(oracle) - mean(dr)

Unit = one training seed's mean return. `boot_*`: percentile bootstrap over seeds; `t_*`: Welch t-interval (NaN with < 2 seeds).

> **n = 3 < 5 seeds per method: use the Welch t-interval (`t_lo`, `t_hi`).** With so few seeds the percentile bootstrap is far too narrow and can exclude 0 even for an A/A comparison; do not use `boot_*` for conclusions.

    condition   diff  boot_lo  boot_hi    t_lo    t_hi  n_treatment  n_control preferred_ci
          all 262.95   184.36   341.54  119.67  406.23            3          3      welch_t
 min_gain<0.5 216.89   165.73   283.53   71.20  362.58            3          3      welch_t
min_gain>=0.5 344.84   186.40   486.48   41.33  648.35            3          3      welch_t
      nominal 732.18   280.54  1183.82 -117.30 1581.67            3          3      welch_t

## Feasibility (best return over ALL methods and seeds < 500)

- infeasible parameter sets: **14 / 50**

Gain features of infeasible vs feasible sets:

      sets  n  min_gain_mean  min_gain_max  mean_gain_mean  mass_mean  friction_mean
infeasible 14           0.29          0.81            0.67       0.88           1.09
  feasible 36           0.52          1.27            0.86       1.01           0.99

Weakest actuator (argmin gain) among infeasible sets (n_total = all sets with that weakest joint):

weakest_actuator  n_infeasible  n_total
     thigh_joint             1       17
       leg_joint             6       16
      foot_joint             7       17

Infeasible sets:

 param_idx  best_return      best_run  min_gain weakest_actuator_name  mean_gain  mass_scale  friction_scale
         1       335.94 oracle/seed_3      0.16             leg_joint       0.64        0.77            1.26
         3       316.55 oracle/seed_1      0.20            foot_joint       0.88        0.83            1.42
         9       331.24 oracle/seed_1      0.26            foot_joint       0.69        0.68            1.40
        10       265.65 oracle/seed_2      0.15            foot_joint       0.55        1.06            1.34
        18       495.96 oracle/seed_3      0.49             leg_joint       0.85        1.29            1.12
        19       393.53 oracle/seed_1      0.32            foot_joint       0.57        0.68            1.09
        21       409.02 oracle/seed_1      0.27            foot_joint       0.44        0.68            0.83
        26       363.17 oracle/seed_3      0.12             leg_joint       0.54        0.72            0.66
        27       447.34     dr/seed_3      0.81           thigh_joint       0.97        0.92            1.48
        34       414.97 oracle/seed_3      0.15            foot_joint       0.71        0.61            0.59
        36       452.91 oracle/seed_3      0.45            foot_joint       0.78        0.90            1.38
        42       481.61 oracle/seed_3      0.30             leg_joint       0.72        0.85            0.72
        44       392.66 oracle/seed_3      0.24             leg_joint       0.57        1.06            0.92
        45       440.87 oracle/seed_1      0.14             leg_joint       0.51        1.32            1.05

## Survival (max episode length 1000)

`length` = steps alive; `fall` = fraction of episodes ending before the time limit; `return_per_step` = return / length (reward rate while alive). Mean over seeds of seed-level means.

method     condition  n_seeds  return  length  fall  return_per_step
    dr           all        3  395.42  148.36  1.00             2.60
    dr  min_gain<0.5        3  362.64  139.75  1.00             2.54
    dr min_gain>=0.5        3  453.70  163.68  1.00             2.71
    dr       nominal        3  533.43  189.33  1.00             2.69
oracle           all        3  658.37  231.56  0.99             2.75
oracle  min_gain<0.5        3  579.53  210.90  1.00             2.66
oracle min_gain>=0.5        3  798.54  268.29  0.98             2.92
oracle       nominal        3 1265.61  397.63  1.00             3.21

Per seed (all parameter sets):

method  seed  return|all  length|all  fall|all  return_per_step|all
    dr     1      440.61      172.18      1.00                 2.49
    dr     2      425.64      156.76      1.00                 2.62
    dr     3      320.01      116.15      1.00                 2.69
oracle     1      678.51      229.72      1.00                 2.88
oracle     2      590.72      219.79      1.00                 2.56
oracle     3      705.88      245.17      0.98                 2.82

Seed-level difference oracle - dr (Welch t):

> **n = 3 < 5 seeds per method: use the Welch t-interval (`t_lo`, `t_hi`).** With so few seeds the percentile bootstrap is far too narrow and can exclude 0 even for an A/A comparison; do not use `boot_*` for conclusions.

    condition          metric   diff    t_lo    t_hi  n_treatment  n_control
          all          return 262.95  119.67  406.23            3          3
          all          length  83.20   21.98  144.41            3          3
          all            fall  -0.01   -0.04    0.02            3          3
          all return_per_step   0.15   -0.20    0.50            3          3
 min_gain<0.5          return 216.89   71.20  362.58            3          3
 min_gain<0.5          length  71.15    6.32  135.98            3          3
 min_gain<0.5            fall   0.00    0.00    0.00            3          3
 min_gain<0.5 return_per_step   0.12   -0.10    0.34            3          3
min_gain>=0.5          return 344.84   41.33  648.35            3          3
min_gain>=0.5          length 104.61   30.11  179.12            3          3
min_gain>=0.5            fall  -0.02   -0.10    0.06            3          3
min_gain>=0.5 return_per_step   0.21   -0.38    0.80            3          3
      nominal          return 732.18 -117.30 1581.67            3          3
      nominal          length 208.30  -81.15  497.75            3          3
      nominal            fall   0.00    0.00    0.00            3          3
      nominal return_per_step   0.52   -0.94    1.98            3          3

Reading: a large `length` gain with an unchanged `return_per_step` means the advantage comes from falling less; an unchanged `length` with a higher `return_per_step` means running faster while alive.

## Convergence (training curves, stochastic policy)

`slope_per_1M`: least-squares slope of the training episodic return over the last 20% of steps (return per 1M steps), t-interval over seeds. `tail_diff`: mean of the last 10% minus the 10% before it.

method  n_seeds  final_return(last10%)  slope_per_1M  slope_t_lo  slope_t_hi  slope_rel_%_per_1M  seeds_slope>0  tail_diff(last10%-prev10%)  tail_t_lo  tail_t_hi
    dr        3                 400.91       -395.13    -1652.16      861.90              -98.56              0                      -32.14    -108.91      44.62
oracle        3                 704.55       -193.98    -1251.41      863.45              -27.53              1                        0.39     -54.19      54.97

## Split by weakest actuator gain (threshold 0.5), IQM

Method rows: IQM with rliable CI. Difference row: IQM difference with paired bootstrap CI.

        group  n_param_sets       row  value  ci_low  ci_high   mean
 min_gain<0.5            32        dr 322.94  306.13   340.15 362.64
 min_gain<0.5            32    oracle 486.30  455.56   521.05 579.53
 min_gain<0.5            32 oracle-dr 163.36   73.83   283.34    NaN
min_gain>=0.5            18        dr 400.60  367.28   438.07 453.70
min_gain>=0.5            18    oracle 732.70  640.26   826.64 798.54
min_gain>=0.5            18 oracle-dr 332.10  123.21   573.88    NaN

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

