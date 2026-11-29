# Gap test summary: Hopper-v5 (auto-generated from eval CSVs)

## All parameter sets (IQM over seed x parameter-set cells)

method  n_seeds  n_param_sets    iqm  ci_low  ci_high   mean  nominal_eval_mean
    dr        3            50 450.66  425.38   485.84 590.96            1060.06
oracle        3            50 627.47  592.72   663.47 787.40            1658.77

## Decision: IQM(oracle) - IQM(dr), paired bootstrap

- difference: 176.81  (paired bootstrap 95% CI [38.56, 288.25])
- difference relative to |IQM(dr)|: 0.392  (reported only; not part of the rule)
- seeds per method (min): 3
- decision: NO DECISION: fewer than 5 seeds per method

## Per-seed mean returns

Mean over parameter sets in each condition (group sizes: min_gain<0.5: 32, min_gain>=0.5: 18); `nominal` = mean over nominal-parameter episodes.

method  seed   all  min_gain<0.5  min_gain>=0.5  nominal
    dr     1 601.2         496.1          788.2   1477.8
    dr     2 431.7         405.6          478.2    667.1
    dr     3 739.9         578.1         1027.5   1035.3
oracle     1 693.6         599.3          861.3    991.7
oracle     2 962.4         678.6         1466.9   2905.4
oracle     3 706.2         647.4          810.6   1079.2

## Failed seeds (seed mean over all parameter sets < 0.5 x median of dr seed means = 300.6)

method  n_seeds  n_failed failed_seeds
    dr        3         0            -
oracle        3         0            -

## Seed-level difference: mean(oracle) - mean(dr)

Unit = one training seed's mean return. `boot_*`: percentile bootstrap over seeds; `t_*`: Welch t-interval (NaN with < 2 seeds).

> **n = 3 < 5 seeds per method: use the Welch t-interval (`t_lo`, `t_hi`).** With so few seeds the percentile bootstrap is far too narrow and can exclude 0 even for an A/A comparison; do not use `boot_*` for conclusions.

    condition   diff  boot_lo  boot_hi     t_lo    t_hi  n_treatment  n_control preferred_ci
          all 196.45     4.13   388.77  -150.49  543.38            3          3      welch_t
 min_gain<0.5 148.54    63.66   236.21   -32.71  329.79            3          3      welch_t
min_gain>=0.5 281.62  -120.22   702.23  -473.86 1037.11            3          3      welch_t
      nominal 598.71  -309.43  1845.33 -1748.09 2945.50            3          3      welch_t

## Feasibility (best return over ALL methods and seeds < 500)

- infeasible parameter sets: **11 / 50**

Gain features of infeasible vs feasible sets:

      sets  n  min_gain_mean  min_gain_max  mean_gain_mean  mass_mean  friction_mean
infeasible 11           0.30          0.81            0.68       0.90           1.13
  feasible 39           0.50          1.27            0.85       1.00           0.99

Weakest actuator (argmin gain) among infeasible sets (n_total = all sets with that weakest joint):

weakest_actuator  n_infeasible  n_total
     thigh_joint             2       17
       leg_joint             3       16
      foot_joint             6       17

Infeasible sets:

 param_idx  best_return      best_run  min_gain weakest_actuator_name  mean_gain  mass_scale  friction_scale
         1       362.59 oracle/seed_2      0.16             leg_joint       0.64        0.86            1.26
         3       336.37 oracle/seed_2      0.20            foot_joint       0.88        0.90            1.42
         4       440.89     dr/seed_3      0.64            foot_joint       1.01        0.97            1.48
         9       336.21 oracle/seed_2      0.26            foot_joint       0.69        0.81            1.40
        10       262.69 oracle/seed_2      0.15            foot_joint       0.55        1.03            1.34
        19       374.80 oracle/seed_2      0.32            foot_joint       0.57        0.81            1.09
        21       400.02 oracle/seed_3      0.27            foot_joint       0.44        0.81            0.83
        26       376.09 oracle/seed_2      0.12             leg_joint       0.54        0.83            0.66
        27       452.69 oracle/seed_2      0.81           thigh_joint       0.97        0.95            1.48
        44       443.63 oracle/seed_3      0.24             leg_joint       0.57        1.04            0.92
        48       467.48 oracle/seed_1      0.16           thigh_joint       0.59        0.93            0.52

## Survival (max episode length 1000)

`length` = steps alive; `fall` = fraction of episodes ending before the time limit; `return_per_step` = return / length (reward rate while alive). Mean over seeds of seed-level means.

method     condition  n_seeds  return  length  fall  return_per_step
    dr           all        3  590.96  208.18  0.99             2.69
    dr  min_gain<0.5        3  493.27  181.98  1.00             2.59
    dr min_gain>=0.5        3  764.63  254.74  0.98             2.86
    dr       nominal        3 1060.06  333.10  1.00             3.18
oracle           all        3  787.40  294.54  0.93             2.68
oracle  min_gain<0.5        3  641.80  251.98  0.96             2.56
oracle min_gain>=0.5        3 1046.25  370.21  0.87             2.89
oracle       nominal        3 1658.77  554.67  0.67             3.05

Per seed (all parameter sets):

method  seed  return|all  length|all  fall|all  return_per_step|all
    dr     1      601.24      216.97      1.00                 2.63
    dr     2      431.72      160.74      1.00                 2.64
    dr     3      739.91      246.82      0.98                 2.81
oracle     1      693.63      244.39      1.00                 2.78
oracle     2      962.40      357.80      0.84                 2.61
oracle     3      706.18      281.44      0.95                 2.65

Seed-level difference oracle - dr (Welch t):

> **n = 3 < 5 seeds per method: use the Welch t-interval (`t_lo`, `t_hi`).** With so few seeds the percentile bootstrap is far too narrow and can exclude 0 even for an A/A comparison; do not use `boot_*` for conclusions.

    condition          metric   diff     t_lo    t_hi  n_treatment  n_control
          all          return 196.45  -150.49  543.38            3          3
          all          length  86.37   -33.32  206.06            3          3
          all            fall  -0.06    -0.26    0.13            3          3
          all return_per_step  -0.01    -0.23    0.21            3          3
 min_gain<0.5          return 148.54   -32.71  329.79            3          3
 min_gain<0.5          length  69.99    10.61  129.38            3          3
 min_gain<0.5            fall  -0.04    -0.12    0.04            3          3
 min_gain<0.5 return_per_step  -0.03    -0.24    0.18            3          3
min_gain>=0.5          return 281.62  -473.86 1037.11            3          3
min_gain>=0.5          length 115.47  -156.92  387.87            3          3
min_gain>=0.5            fall  -0.11    -0.54    0.31            3          3
min_gain>=0.5 return_per_step   0.03    -0.20    0.25            3          3
      nominal          return 598.71 -1748.09 2945.50            3          3
      nominal          length 221.57  -635.49 1078.62            3          3
      nominal            fall  -0.33    -1.77    1.10            3          3
      nominal return_per_step  -0.13    -0.44    0.18            3          3

Reading: a large `length` gain with an unchanged `return_per_step` means the advantage comes from falling less; an unchanged `length` with a higher `return_per_step` means running faster while alive.

## Convergence (training curves, stochastic policy)

`slope_per_1M`: least-squares slope of the training episodic return over the last 20% of steps (return per 1M steps), t-interval over seeds. `tail_diff`: mean of the last 10% minus the 10% before it.

method  n_seeds  final_return(last10%)  slope_per_1M  slope_t_lo  slope_t_hi  slope_rel_%_per_1M  seeds_slope>0  tail_diff(last10%-prev10%)  tail_t_lo  tail_t_hi
    dr        3                 579.70         87.65     -542.94      718.25               15.12              2                       -2.35     -86.76      82.06
oracle        3                 720.50       1254.49     -975.13     3484.11              174.11              3                       71.80     -85.08     228.68

## Split by weakest actuator gain (threshold 0.5), IQM

Method rows: IQM with rliable CI. Difference row: IQM difference with paired bootstrap CI.

        group  n_param_sets       row  value  ci_low  ci_high    mean
 min_gain<0.5            32        dr 386.53  363.69   418.39  493.27
 min_gain<0.5            32    oracle 524.76  492.85   557.56  641.80
 min_gain<0.5            32 oracle-dr 138.24   30.63   241.95     NaN
min_gain>=0.5            18        dr 583.28  511.05   680.41  764.63
min_gain>=0.5            18    oracle 874.87  801.93   954.99 1046.25
min_gain>=0.5            18 oracle-dr 291.59  -33.93   735.56     NaN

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

