# Gap test summary: Hopper-v5 (auto-generated from eval CSVs)

## All parameter sets (IQM over seed x parameter-set cells)

     method  n_seeds  n_param_sets    iqm  ci_low  ci_high   mean  nominal_eval_mean
    nominal       10            50 334.14  323.63   343.44 471.56            3285.75
         dr       10            50 493.00  475.17   512.77 652.95            1531.10
     oracle       10            50 633.92  616.54   651.71 787.44            1527.83
history_mlp       10            50 480.67  468.27   493.99 589.12            1172.65
hmlp_frozen       10            50 535.47  517.99   554.92 718.57            1317.23
        rma       10            50 605.60  585.59   624.52 734.52            1134.23
 rma_true_z       10            50 677.28  655.69   701.85 838.51            1520.46
rma_const_z       10            50 419.46  408.50   431.68 615.56            1520.46

## Decision: IQM(oracle) - IQM(dr), paired bootstrap

- difference: 140.93  (paired bootstrap 95% CI [47.10, 243.80])
- difference relative to |IQM(dr)|: 0.286  (reported only; not part of the rule)
- seeds per method (min): 10
- decision: GAP EXISTS (CI of M5 - M1 is entirely above 0)

## Per-seed mean returns

Mean over parameter sets in each condition (group sizes: min_gain<0.5: 32, min_gain>=0.5: 18); `nominal` = mean over nominal-parameter episodes.

     method  seed    all  min_gain<0.5  min_gain>=0.5  nominal
    nominal     1  517.9         379.7          763.5   3143.9
    nominal     2  719.9         476.2         1153.3   3515.4
    nominal     3  394.4         289.7          580.5   3686.9
    nominal     4  218.7          99.0          431.4   3831.8
    nominal     5  612.4         497.2          817.2   2576.0
    nominal     6  361.6         263.2          536.5   3517.1
    nominal     7  402.4         330.5          530.4   2825.0
    nominal     8  427.2         206.1          820.5   3563.3
    nominal     9  626.2         351.9         1113.7   2758.0
    nominal    10  434.9         353.9          579.0   3440.1
         dr     1  525.1         417.8          715.9   1171.2
         dr     2  547.5         483.1          661.9    917.9
         dr     3  711.5         622.5          869.8   1257.4
         dr     4  850.0         725.1         1072.0   1882.8
         dr     5  540.9         456.0          691.8   1415.5
         dr     6 1000.5         842.9         1280.6   2797.9
         dr     7  595.9         542.6          690.6   1085.5
         dr     8  601.9         484.2          811.3   1238.5
         dr     9  505.4         433.3          633.5    734.9
         dr    10  650.9         641.1          668.2   2809.5
     oracle     1  797.8         629.8         1096.5   1215.1
     oracle     2  838.2         768.4          962.3   1238.8
     oracle     3  752.7         682.8          877.0   1190.1
     oracle     4  680.9         634.6          763.2   1008.0
     oracle     5  939.1         712.5         1342.0   3070.9
     oracle     6  884.5         688.1         1233.7   1377.0
     oracle     7  659.4         557.7          840.1   1039.3
     oracle     8  854.5         658.2         1203.6   3076.3
     oracle     9  750.6         559.8         1089.7   1060.3
     oracle    10  716.7         605.3          914.8   1002.7
history_mlp     1  554.6         516.3          622.7   1182.7
history_mlp     2  655.3         509.0          915.3   1392.5
history_mlp     3  504.1         445.2          608.9   1014.6
history_mlp     4  639.6         540.9          815.1   1278.6
history_mlp     5  608.0         566.6          681.7   1041.0
history_mlp     6  545.3         461.2          694.8   1048.0
history_mlp     7  592.8         512.5          735.6   1070.5
history_mlp     8  599.4         469.3          830.6   1183.3
history_mlp     9  646.5         551.8          815.0   1300.1
history_mlp    10  545.6         470.7          678.7   1215.3
hmlp_frozen     1  660.8         597.8          772.6   1139.7
hmlp_frozen     2  904.7         680.4         1303.3   2465.6
hmlp_frozen     3  649.1         522.2          874.5   1108.2
hmlp_frozen     4  595.6         544.2          686.8   1016.1
hmlp_frozen     5  996.1         839.1         1275.3   1480.0
hmlp_frozen     6  572.1         424.4          834.9   1688.7
hmlp_frozen     7  603.6         501.5          785.3    858.3
hmlp_frozen     8  936.9         682.4         1389.4   1518.2
hmlp_frozen     9  673.7         544.6          903.1   1000.7
hmlp_frozen    10  593.2         495.5          767.0    896.7
        rma     1  681.8         562.3          894.4   1399.6
        rma     2  553.3         514.9          621.6    233.0
        rma     3  803.0         674.8         1031.0    738.2
        rma     4  792.6         694.1          967.7   1103.7
        rma     5  804.7         655.3         1070.2   1399.4
        rma     6  837.7         687.9         1103.9   1497.2
        rma     7  710.3         585.2          932.8   1301.5
        rma     8  783.3         673.8          978.0   1939.8
        rma     9  674.7         565.4          869.0    880.2
        rma    10  703.7         593.6          899.5    849.7
 rma_true_z     1  784.8         621.6         1075.0   1552.3
 rma_true_z     2  559.5         538.1          597.5    240.5
 rma_true_z     3 1006.6         854.2         1277.5   2139.9
 rma_true_z     4  826.5         684.1         1079.7   1531.2
 rma_true_z     5  902.5         768.0         1141.5   1528.5
 rma_true_z     6 1107.6         823.7         1612.3   3581.8
 rma_true_z     7  753.0         602.6         1020.2   1432.5
 rma_true_z     8  847.5         669.1         1164.8    994.7
 rma_true_z     9  876.0         745.9         1107.3    954.6
 rma_true_z    10  721.1         626.8          888.7   1248.6
rma_const_z     1  599.0         482.8          805.4   1552.3
rma_const_z     2  473.2         402.5          598.8    240.5
rma_const_z     3  792.6         650.5         1045.1   2139.9
rma_const_z     4  630.7         479.7          899.1   1531.2
rma_const_z     5  692.2         598.4          859.0   1528.5
rma_const_z     6  624.6         446.4          941.4   3581.8
rma_const_z     7  551.9         544.9          564.5   1432.5
rma_const_z     8  550.5         535.9          576.5    994.7
rma_const_z     9  686.7         506.3         1007.4    954.6
rma_const_z    10  554.2         477.9          689.9   1248.6

## Failed seeds (seed mean over all parameter sets < 0.5 x median of dr seed means = 299.5)

     method  n_seeds  n_failed failed_seeds
    nominal       10         1            4
         dr       10         0            -
     oracle       10         0            -
history_mlp       10         0            -
hmlp_frozen       10         0            -
        rma       10         0            -
 rma_true_z       10         0            -
rma_const_z       10         0            -

## Seed-level difference: mean(oracle) - mean(dr)

Unit = one training seed's mean return. `boot_*`: percentile bootstrap over seeds; `t_*`: Welch t-interval (NaN with < 2 seeds).

    condition   diff  boot_lo  boot_hi    t_lo   t_hi  n_treatment  n_control preferred_ci
          all 134.49    21.86   234.67    9.74 259.24           10         10       either
 min_gain<0.5  84.85   -10.31   170.90  -21.20 190.90           10         10       either
min_gain>=0.5 222.73    48.83   382.76   33.43 412.02           10         10       either
      nominal  -3.27  -619.89   676.44 -737.58 731.05           10         10       either

## Extra pairwise comparisons (all parameter sets; reported only, no decision)

IQM diff: paired bootstrap over (seeds, parameter sets). seed_*: seed-level means (Welch t and bootstrap).

                   pair  iqm_diff  iqm_ci_low  iqm_ci_high  seed_mean_diff  seed_t_lo  seed_t_hi  seed_boot_lo  seed_boot_hi  n_treatment  n_control preferred_ci
             dr-nominal    158.86       83.90       259.83          181.39      36.39     326.39         55.69        319.91           10         10       either
         hmlp_frozen-dr     42.47      -37.71       151.74           65.62     -85.51     216.75        -68.72        200.69           10         10       either
hmlp_frozen-history_mlp     54.80       -6.33       136.06          129.45      11.27     247.63         36.57        234.27           10         10       either
        rma-hmlp_frozen     70.13      -22.35       147.40           15.95    -108.47     140.37        -96.42        114.03           10         10       either
              oracle-dr    140.93       47.10       243.80          134.49       9.74     259.24         21.86        234.67           10         10       either
        rma-rma_const_z    186.14      104.43       272.28          118.96      35.51     202.41         45.52        189.22           10         10       either

## Feasibility (best return over ALL methods and seeds < 500)

- infeasible parameter sets: **8 / 50**

Gain features of infeasible vs feasible sets:

      sets  n  min_gain_mean  min_gain_max  mean_gain_mean  mass_mean  friction_mean
infeasible  8           0.22          0.32            0.63       0.75           1.02
  feasible 42           0.50          1.27            0.84       1.01           1.02

Weakest actuator (argmin gain) among infeasible sets (n_total = all sets with that weakest joint):

weakest_actuator  n_infeasible  n_total
     thigh_joint             0       17
       leg_joint             3       16
      foot_joint             5       17

Infeasible sets:

 param_idx  best_return          best_run  min_gain weakest_actuator_name  mean_gain  mass_scale  friction_scale
         1       441.70     oracle/seed_8      0.16             leg_joint       0.64        0.77            1.26
         3       381.79     oracle/seed_2      0.20            foot_joint       0.88        0.83            1.42
         9       344.39 rma_true_z/seed_1      0.26            foot_joint       0.69        0.68            1.40
        19       493.07     oracle/seed_8      0.32            foot_joint       0.57        0.68            1.09
        21       461.22     oracle/seed_3      0.27            foot_joint       0.44        0.68            0.83
        26       384.92        rma/seed_3      0.12             leg_joint       0.54        0.72            0.66
        34       391.36 rma_true_z/seed_5      0.15            foot_joint       0.71        0.61            0.59
        44       499.32 rma_true_z/seed_4      0.24             leg_joint       0.57        1.06            0.92

## Survival (max episode length 1000)

`length` = steps alive; `fall` = fraction of episodes ending before the time limit; `return_per_step` = return / length (reward rate while alive). Mean over seeds of seed-level means.

     method     condition  n_seeds  return  length  fall  return_per_step
    nominal           all       10  471.56  159.54  0.98             2.55
    nominal  min_gain<0.5       10  324.74  122.08  0.99             2.35
    nominal min_gain>=0.5       10  732.58  226.13  0.96             2.90
    nominal       nominal       10 3285.75  899.73  0.26             3.68
         dr           all       10  652.95  233.51  0.98             2.63
         dr  min_gain<0.5       10  564.86  211.19  0.98             2.53
         dr min_gain>=0.5       10  809.56  273.18  0.99             2.80
         dr       nominal       10 1531.10  487.07  0.90             3.14
     oracle           all       10  787.44  271.56  0.97             2.82
     oracle  min_gain<0.5       10  649.71  235.28  0.98             2.68
     oracle min_gain>=0.5       10 1032.29  336.06  0.94             3.07
     oracle       nominal       10 1527.83  467.69  0.83             3.28
history_mlp           all       10  589.12  203.75  1.00             2.74
history_mlp  min_gain<0.5       10  504.35  182.25  1.00             2.64
history_mlp min_gain>=0.5       10  739.82  241.99  0.99             2.92
history_mlp       nominal       10 1172.65  356.57  1.00             3.29
hmlp_frozen           all       10  718.57  249.43  0.98             2.69
hmlp_frozen  min_gain<0.5       10  583.21  211.99  0.99             2.59
hmlp_frozen min_gain>=0.5       10  959.22  315.99  0.97             2.87
hmlp_frozen       nominal       10 1317.23  412.24  1.00             3.16
        rma           all       10  734.52  253.34  0.97             2.80
        rma  min_gain<0.5       10  620.73  223.77  0.99             2.68
        rma min_gain>=0.5       10  936.80  305.92  0.95             3.02
        rma       nominal       10 1134.23  340.38  0.98             3.23
 rma_true_z           all       10  838.51  284.87  0.96             2.86
 rma_true_z  min_gain<0.5       10  693.42  247.13  0.97             2.71
 rma_true_z min_gain>=0.5       10 1096.45  351.95  0.94             3.13
 rma_true_z       nominal       10 1520.46  449.66  0.89             3.25
rma_const_z           all       10  615.56  206.03  0.98             2.78
rma_const_z  min_gain<0.5       10  512.54  178.74  0.99             2.70
rma_const_z min_gain>=0.5       10  798.71  254.53  0.95             2.92
rma_const_z       nominal       10 1520.46  449.66  0.89             3.25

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
         dr     1      525.12      198.10      1.00                 2.55
         dr     2      547.46      194.71      1.00                 2.68
         dr     3      711.55      270.12      1.00                 2.54
         dr     4      849.98      289.28      0.99                 2.65
         dr     5      540.88      197.73      0.97                 2.52
         dr     6     1000.47      341.49      0.93                 2.72
         dr     7      595.86      213.64      1.00                 2.68
         dr     8      601.94      205.66      1.00                 2.74
         dr     9      505.40      170.62      1.00                 2.82
         dr    10      650.86      253.73      0.95                 2.35
     oracle     1      797.84      270.40      0.96                 2.87
     oracle     2      838.20      286.60      0.98                 2.86
     oracle     3      752.70      270.66      0.97                 2.81
     oracle     4      680.88      232.73      0.99                 2.85
     oracle     5      939.12      320.43      0.89                 2.81
     oracle     6      884.51      310.08      0.92                 2.84
     oracle     7      659.35      224.69      1.00                 2.84
     oracle     8      854.51      297.16      0.96                 2.74
     oracle     9      750.60      249.89      0.98                 2.82
     oracle    10      716.68      252.92      1.00                 2.77
history_mlp     1      554.61      196.55      1.00                 2.67
history_mlp     2      655.26      218.94      0.99                 2.83
history_mlp     3      504.14      172.08      1.00                 2.80
history_mlp     4      639.61      214.92      1.00                 2.83
history_mlp     5      608.03      213.92      1.00                 2.70
history_mlp     6      545.31      200.31      1.00                 2.59
history_mlp     7      592.80      203.97      1.00                 2.78
history_mlp     8      599.36      210.39      0.99                 2.68
history_mlp     9      646.53      224.81      0.99                 2.69
history_mlp    10      545.56      181.66      1.00                 2.84
hmlp_frozen     1      660.76      238.96      1.00                 2.65
hmlp_frozen     2      904.66      287.49      0.99                 2.87
hmlp_frozen     3      649.05      224.91      1.00                 2.71
hmlp_frozen     4      595.56      212.73      1.00                 2.65
hmlp_frozen     5      996.10      344.42      0.90                 2.68
hmlp_frozen     6      572.15      209.46      1.00                 2.57
hmlp_frozen     7      603.64      208.65      1.00                 2.74
hmlp_frozen     8      936.90      314.02      0.98                 2.77
hmlp_frozen     9      673.68      240.15      0.97                 2.63
hmlp_frozen    10      593.22      213.52      1.00                 2.65
        rma     1      681.84      230.21      0.99                 2.88
        rma     2      553.28      200.32      1.00                 2.68
        rma     3      803.00      282.94      0.93                 2.75
        rma     4      792.64      278.22      0.98                 2.80
        rma     5      804.67      274.70      0.97                 2.81
        rma     6      837.68      281.62      0.94                 2.81
        rma     7      710.32      250.74      0.98                 2.76
        rma     8      783.32      264.77      0.98                 2.85
        rma     9      674.68      233.82      0.99                 2.80
        rma    10      703.74      236.10      0.98                 2.90
 rma_true_z     1      784.84      266.49      0.97                 2.87
 rma_true_z     2      559.48      203.82      1.00                 2.67
 rma_true_z     3     1006.58      338.58      0.91                 2.89
 rma_true_z     4      826.52      284.71      0.98                 2.84
 rma_true_z     5      902.47      310.82      0.94                 2.82
 rma_true_z     6     1107.64      358.33      0.90                 3.01
 rma_true_z     7      752.96      254.22      0.99                 2.88
 rma_true_z     8      847.55      287.04      0.95                 2.86
 rma_true_z     9      876.01      296.96      0.94                 2.87
 rma_true_z    10      721.07      247.71      0.98                 2.92
rma_const_z     1      598.95      197.62      0.98                 2.83
rma_const_z     2      473.19      173.48      1.00                 2.62
rma_const_z     3      792.57      257.77      0.91                 2.78
rma_const_z     4      630.71      212.22      0.98                 2.77
rma_const_z     5      692.23      231.35      0.97                 2.78
rma_const_z     6      624.58      200.68      0.98                 2.83
rma_const_z     7      551.95      193.22      1.00                 2.70
rma_const_z     8      550.52      191.21      1.00                 2.72
rma_const_z     9      686.66      221.01      0.96                 2.86
rma_const_z    10      554.23      181.70      1.00                 2.87

Seed-level difference oracle - dr (Welch t):

    condition          metric   diff    t_lo   t_hi  n_treatment  n_control
          all          return 134.49    9.74 259.24           10         10
          all          length  38.05   -4.02  80.12           10         10
          all            fall  -0.02   -0.05   0.01           10         10
          all return_per_step   0.19    0.09   0.29           10         10
 min_gain<0.5          return  84.85  -21.20 190.90           10         10
 min_gain<0.5          length  24.08  -13.92  62.08           10         10
 min_gain<0.5            fall  -0.00   -0.03   0.02           10         10
 min_gain<0.5 return_per_step   0.15    0.06   0.24           10         10
min_gain>=0.5          return 222.73   33.43 412.02           10         10
min_gain>=0.5          length  62.88   -0.50 126.26           10         10
min_gain>=0.5            fall  -0.05   -0.11   0.01           10         10
min_gain>=0.5 return_per_step   0.27    0.14   0.40           10         10
      nominal          return  -3.27 -737.58 731.05           10         10
      nominal          length -19.38 -250.07 211.31           10         10
      nominal            fall  -0.07   -0.34   0.20           10         10
      nominal return_per_step   0.14    0.04   0.24           10         10

Reading: a large `length` gain with an unchanged `return_per_step` means the advantage comes from falling less; an unchanged `length` with a higher `return_per_step` means running faster while alive.

## Convergence (training curves, stochastic policy)

`slope_per_1M`: least-squares slope of the training episodic return over the last 20% of steps (return per 1M steps), t-interval over seeds. `tail_diff`: mean of the last 10% minus the 10% before it.

     method  n_seeds  final_return(last10%)  slope_per_1M  slope_t_lo  slope_t_hi  slope_rel_%_per_1M  seeds_slope>0  tail_diff(last10%-prev10%)  tail_t_lo  tail_t_hi
    nominal       10                2951.19        415.20      -12.07      842.47               14.07              8                       76.97      -7.40     161.34
         dr       10                 740.60        -33.09     -252.50      186.32               -4.47              5                       -2.49     -48.63      43.66
     oracle       10                 879.28         85.87      -79.37      251.11                9.77              7                       12.68     -28.11      53.47
history_mlp       10                 624.08          0.51     -122.64      123.65                0.08              5                       -6.80     -31.27      17.67
hmlp_frozen       10                 766.45         19.80     -178.97      218.57                2.58              6                       -0.11     -42.37      42.15
        rma       10                 908.93        211.89     -140.26      564.04               23.31              7                       42.45     -10.20      95.09
 rma_true_z        0                    NaN           NaN         NaN         NaN                 NaN              0                         NaN        NaN        NaN
rma_const_z        0                    NaN           NaN         NaN         NaN                 NaN              0                         NaN        NaN        NaN

## Phase-2 comparisons (all parameter sets; seed-level)

`welch_*`: Welch t-interval over independent seeds. `paired_*`: paired t-interval over seeds, only for rma_true_z / rma_const_z vs rma, which are evaluations of the SAME trained models (same seeds, same parameter sets, same episode seeds).

                   pair          metric   diff  welch_lo  welch_hi  n_treatment  n_control  paired_lo  paired_hi
        rma-history_mlp          return 145.40     77.93    212.87           10         10        NaN        NaN
        rma-history_mlp          length  49.59     27.76     71.42           10         10        NaN        NaN
        rma-history_mlp            fall  -0.02     -0.04     -0.01           10         10        NaN        NaN
        rma-history_mlp return_per_step   0.06     -0.01      0.13           10         10        NaN        NaN
         history_mlp-dr          return -63.83   -180.97     53.31           10         10        NaN        NaN
         history_mlp-dr          length -29.75    -68.82      9.31           10         10        NaN        NaN
         history_mlp-dr            fall   0.01     -0.01      0.03           10         10        NaN        NaN
         history_mlp-dr return_per_step   0.11      0.01      0.22           10         10        NaN        NaN
                 rma-dr          return  81.57    -41.90    205.03           10         10        NaN        NaN
                 rma-dr          length  19.84    -21.12     60.79           10         10        NaN        NaN
                 rma-dr            fall  -0.01     -0.03      0.01           10         10        NaN        NaN
                 rma-dr return_per_step   0.18      0.07      0.28           10         10        NaN        NaN
             oracle-rma          return  52.92    -30.46    136.30           10         10        NaN        NaN
             oracle-rma          length  18.21    -10.01     46.43           10         10        NaN        NaN
             oracle-rma            fall  -0.01     -0.04      0.02           10         10        NaN        NaN
             oracle-rma return_per_step   0.02     -0.04      0.07           10         10        NaN        NaN
         rma_true_z-rma          return 103.99    -14.38    222.37           10         10      38.99     169.00
         rma_true_z-rma          length  31.52     -4.19     67.23           10         10      12.53      50.52
         rma_true_z-rma            fall  -0.02     -0.05      0.01           10         10      -0.03      -0.00
         rma_true_z-rma return_per_step   0.06     -0.01      0.13           10         10       0.01       0.11
 rma_true_z-rma_const_z          return 222.95    103.17    342.74           10         10     147.95     297.95
 rma_true_z-rma_const_z          length  78.84     43.81    113.87           10         10      55.62     102.07
 rma_true_z-rma_const_z            fall  -0.02     -0.05      0.01           10         10      -0.04      -0.00
 rma_true_z-rma_const_z return_per_step   0.09      0.01      0.16           10         10       0.04       0.13
             dr-nominal          return 181.39     36.39    326.39           10         10        NaN        NaN
             dr-nominal          length  73.97     29.13    118.81           10         10        NaN        NaN
             dr-nominal            fall   0.00     -0.02      0.03           10         10        NaN        NaN
             dr-nominal return_per_step   0.08     -0.13      0.29           10         10        NaN        NaN
         hmlp_frozen-dr          return  65.62    -85.51    216.75           10         10        NaN        NaN
         hmlp_frozen-dr          length  15.92    -32.13     63.97           10         10        NaN        NaN
         hmlp_frozen-dr            fall   0.00     -0.03      0.03           10         10        NaN        NaN
         hmlp_frozen-dr return_per_step   0.06     -0.04      0.17           10         10        NaN        NaN
hmlp_frozen-history_mlp          return 129.45     11.27    247.63           10         10        NaN        NaN
hmlp_frozen-history_mlp          length  45.68      9.89     81.46           10         10        NaN        NaN
hmlp_frozen-history_mlp            fall  -0.01     -0.04      0.01           10         10        NaN        NaN
hmlp_frozen-history_mlp return_per_step  -0.05     -0.13      0.03           10         10        NaN        NaN
        rma-hmlp_frozen          return  15.95   -108.47    140.37           10         10        NaN        NaN
        rma-hmlp_frozen          length   3.91    -34.02     41.84           10         10        NaN        NaN
        rma-hmlp_frozen            fall  -0.01     -0.04      0.02           10         10        NaN        NaN
        rma-hmlp_frozen return_per_step   0.11      0.04      0.19           10         10        NaN        NaN
              oracle-dr          return 134.49      9.74    259.24           10         10        NaN        NaN
              oracle-dr          length  38.05     -4.02     80.12           10         10        NaN        NaN
              oracle-dr            fall  -0.02     -0.05      0.01           10         10        NaN        NaN
              oracle-dr return_per_step   0.19      0.09      0.29           10         10        NaN        NaN
        rma-rma_const_z          return 118.96     35.51    202.41           10         10        NaN        NaN
        rma-rma_const_z          length  47.32     22.42     72.22           10         10        NaN        NaN
        rma-rma_const_z            fall  -0.00     -0.03      0.02           10         10        NaN        NaN
        rma-rma_const_z return_per_step   0.03     -0.04      0.10           10         10        NaN        NaN

## RMA: z_hat estimation error vs. step within episode (train-range eval sets)

Per seed: mean over parameter sets and episodes alive at step t; then over seeds. Later steps average over fewer episodes (falls end episodes early).

  t  z_mse_mean_over_seeds  seed_min  seed_max  n_seeds
  0                   1.46      1.05      1.91       10
 10                   0.65      0.38      0.95       10
 25                   0.28      0.15      0.44       10
 50                   0.33      0.10      0.55       10
100                   0.24      0.06      0.46       10
200                   0.30      0.14      0.48       10
500                   0.24      0.05      0.53        9
999                   0.22      0.06      0.54        9

### Per dimension

z is an 8-d latent (z = mu(e)); its dimensions are not the physical parameters. Physical errors use a linear probe e ~= A z + b fitted on each trained mu (see eval/zdiag.py): `zhat_decoded_sq_err` = (A z_hat + b - e)^2, `probe_floor_sq_err` = (A z + b - e)^2 (what the probe loses even with the true z). A low probe R^2 means mu does not (linearly) encode that parameter. Units: normalized e (training range -> [-1, 1]).

           param  zhat_decoded_sq_err  probe_floor_sq_err  probe_r2_mean_over_seeds
gain_thigh_joint               0.1049              0.0037                    0.9881
  gain_leg_joint               0.0923              0.0027                    0.9901
 gain_foot_joint               0.0406              0.0021                    0.9934
            mass               0.2123              0.0031                    0.9888
        friction               0.0790              0.0022                    0.9916

latent_dim  sq_err
        z0  0.3300
        z1  0.3543
        z2  0.3060
        z3  0.3720
        z4  0.4449
        z5  0.2791
        z6  0.3193
        z7  0.2664

By step within episode (mean over seeds): `zhat_error_by_t_dim.csv`, `zhat_error_by_t_physical.png`.

## Split by weakest actuator gain (threshold 0.5), IQM

Method rows: IQM with rliable CI. Difference row: IQM difference with paired bootstrap CI.

        group  n_param_sets         row  value  ci_low  ci_high    mean
 min_gain<0.5            32     nominal 277.20  264.61   288.09  324.74
 min_gain<0.5            32          dr 415.68  399.61   431.75  564.86
 min_gain<0.5            32      oracle 517.86  503.70   534.40  649.71
 min_gain<0.5            32 history_mlp 400.74  390.92   410.87  504.35
 min_gain<0.5            32 hmlp_frozen 426.26  411.44   442.58  583.21
 min_gain<0.5            32         rma 503.18  487.43   520.71  620.73
 min_gain<0.5            32  rma_true_z 545.05  528.09   562.85  693.42
 min_gain<0.5            32 rma_const_z 364.41  356.73   372.73  512.54
 min_gain<0.5            32   oracle-dr 102.18   30.20   196.87     NaN
min_gain>=0.5            18     nominal 441.55  422.19   467.63  732.58
min_gain>=0.5            18          dr 654.85  611.74   702.13  809.56
min_gain>=0.5            18      oracle 873.65  825.54   925.59 1032.29
min_gain>=0.5            18 history_mlp 640.83  610.68   678.33  739.82
min_gain>=0.5            18 hmlp_frozen 766.61  720.87   814.89  959.22
min_gain>=0.5            18         rma 828.81  782.82   877.62  936.80
min_gain>=0.5            18  rma_true_z 992.37  937.93  1048.62 1096.45
min_gain>=0.5            18 rma_const_z 528.54  500.12   560.11  798.71
min_gain>=0.5            18   oracle-dr 218.80   35.78   438.85     NaN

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

