# Gap test summary: Hopper-v5 (auto-generated from eval CSVs)

## All parameter sets (IQM over seed x parameter-set cells)

     method  n_seeds  n_param_sets    iqm  ci_low  ci_high    mean  nominal_eval_mean
    nominal       20            50 362.72  356.28   369.66  554.07            3389.71
         dr       20            50 746.03  720.25   773.15  982.45            1891.98
     oracle       20            50 845.37  819.72   873.40 1077.50            1623.56
history_mlp       20            50 631.95  612.77   650.84  734.83            1308.11
        rma       20            50 882.85  858.56   908.63 1047.62            1411.63
 rma_true_z       20            50 924.45  898.04   952.54 1119.96            1491.44
rma_const_z       20            50 472.55  462.52   482.78  680.39            1491.44

## Decision: IQM(oracle) - IQM(dr), paired bootstrap

- difference: 99.34  (paired bootstrap 95% CI [-66.82, 276.05])
- difference relative to |IQM(dr)|: 0.133  (reported only; not part of the rule)
- seeds per method (min): 20
- decision: no clear gap (CI includes 0) -> consider widening gain_range (e.g. 0.1 1.3) and re-running

## Per-seed mean returns

Mean over parameter sets in each condition (group sizes: min_gain<0.5: 23, min_gain>=0.5: 27); `nominal` = mean over nominal-parameter episodes.

     method  seed    all  min_gain<0.5  min_gain>=0.5  nominal
    nominal     1  558.6         405.1          689.4   3143.9
    nominal     2  823.7         446.7         1144.8   3515.4
    nominal     3  591.5         397.4          756.8   3686.9
    nominal     4  294.9         112.6          450.1   3831.8
    nominal     5  766.9         352.4         1120.1   2576.0
    nominal     6  490.4         305.5          647.8   3517.1
    nominal     7  545.0         406.6          662.8   2825.0
    nominal     8  590.2         293.7          842.7   3563.3
    nominal     9  796.9         428.8         1110.4   2758.0
    nominal    10  657.5         311.2          952.6   3440.1
    nominal    11  750.6         298.6         1135.7   3578.5
    nominal    12  454.7         304.2          583.0   3568.6
    nominal    13  480.0         377.7          567.2   3532.4
    nominal    14  509.9         335.7          658.3   3444.7
    nominal    15  529.6         329.1          700.3   3631.7
    nominal    16  720.5         446.0          954.4   3578.0
    nominal    17  448.3         340.1          540.4   3597.3
    nominal    18  403.0         297.6          492.8   3480.6
    nominal    19  234.1         143.7          311.1   2895.8
    nominal    20  435.2         300.2          550.1   3628.8
         dr     1  810.6         658.8          939.8   1204.0
         dr     2  873.5         631.9         1079.4   3009.8
         dr     3 1107.5         892.9         1290.4   1479.3
         dr     4  527.9         470.9          576.5    923.7
         dr     5  838.0         562.5         1072.8   2603.1
         dr     6  783.9         597.7          942.4   1673.0
         dr     7 1085.7         943.2         1207.2   1768.3
         dr     8  836.9         727.9          929.7   2249.5
         dr     9  691.4         630.6          743.2    910.9
         dr    10 1230.4        1016.7         1412.5   1544.7
         dr    11 1743.3        1066.3         2320.0   3348.1
         dr    12  706.7         504.4          879.1   1641.0
         dr    13  494.4         422.1          556.0    718.7
         dr    14 1139.9         922.9         1324.8   1206.5
         dr    15  568.9         442.4          676.7    981.6
         dr    16 1474.9        1171.5         1733.3   3333.0
         dr    17 1544.7         930.8         2067.7   3304.2
         dr    18  627.8         515.8          723.2   1281.5
         dr    19 1231.2         878.7         1531.5   2730.5
         dr    20 1331.4        1101.7         1527.0   1928.3
     oracle     1 1023.7         926.0         1106.9   1047.3
     oracle     2 1141.8         860.1         1381.7   1250.2
     oracle     3 1136.7        1045.8         1214.1   1306.1
     oracle     4 1105.9        1188.6         1035.5   1286.2
     oracle     5  934.4         770.5         1074.0   1644.6
     oracle     6 1367.4        1009.3         1672.5   3350.2
     oracle     7 1440.1        1192.6         1650.9   2498.0
     oracle     8  973.1         745.7         1166.8   1357.6
     oracle     9 1160.1        1068.2         1238.4   1446.5
     oracle    10  940.5         841.8         1024.6   1486.3
     oracle    11  898.4         898.4          898.4    789.9
     oracle    12 1320.0         976.6         1612.5   1626.3
     oracle    13 1137.9        1066.2         1199.0   1272.7
     oracle    14  897.9         646.0         1112.4   1630.2
     oracle    15  922.2         614.9         1183.9   1477.0
     oracle    16 1056.0         882.7         1203.6   1569.6
     oracle    17 1066.6         811.8         1283.7   1879.3
     oracle    18  889.1         664.5         1080.4   2792.7
     oracle    19 1157.2         968.9         1317.7   1330.1
     oracle    20  981.1         802.5         1133.2   1430.2
history_mlp     1  844.8         663.8          999.0    280.1
history_mlp     2  656.2         563.0          735.6   1191.7
history_mlp     3  810.7         560.4         1023.9   1477.0
history_mlp     4  749.3         544.2          923.9   1267.4
history_mlp     5  635.5         529.8          725.5   1379.3
history_mlp     6  723.4         570.2          853.9   1313.8
history_mlp     7  735.6         528.0          912.4   2218.1
history_mlp     8  812.1         604.2          989.3   1789.7
history_mlp     9  658.9         534.8          764.6    965.8
history_mlp    10  802.8         630.2          949.8   1587.9
history_mlp    11  832.4         718.0          929.8   1260.8
history_mlp    12  783.2         651.2          895.7   1674.3
history_mlp    13  617.7         501.5          716.7   1459.1
history_mlp    14  732.3         712.5          749.2   1099.1
history_mlp    15  697.2         624.3          759.4   1042.0
history_mlp    16  726.5         611.3          824.6    981.5
history_mlp    17  677.4         549.7          786.1   1217.3
history_mlp    18  814.4         631.5          970.2   1749.6
history_mlp    19  572.8         509.7          626.6   1138.9
history_mlp    20  813.5         671.2          934.7   1068.9
        rma     1 1320.2        1125.3         1486.3   1567.3
        rma     2 1061.8         954.4         1153.3   1302.2
        rma     3 1118.1         919.7         1287.1   1437.7
        rma     4  800.7         749.8          844.0   1024.2
        rma     5  940.8         840.5         1026.2   1512.7
        rma     6 1047.6         876.8         1193.1   2205.4
        rma     7 1063.8         971.8         1142.3   1001.2
        rma     8  896.4         809.8          970.2   1262.1
        rma     9  842.7         704.6          960.3   1837.7
        rma    10  778.6         699.3          846.3    972.9
        rma    11 1215.9        1107.1         1308.6   1405.1
        rma    12 1116.6         916.5         1287.1   1384.6
        rma    13 1024.2         796.5         1218.1   1300.4
        rma    14 1016.5         808.2         1194.0   1483.0
        rma    15 1143.5         890.1         1359.3   1224.9
        rma    16 1017.1         930.3         1091.0   1191.8
        rma    17 1204.9        1021.7         1360.9   1067.6
        rma    18 1046.5        1066.3         1029.7   1979.9
        rma    19 1138.8         972.4         1280.5   1628.1
        rma    20 1157.5        1018.7         1275.7   1444.0
 rma_true_z     1 1474.6        1272.1         1647.0   1577.3
 rma_true_z     2 1158.1        1005.9         1287.6   1227.7
 rma_true_z     3 1224.5         920.8         1483.2   1507.2
 rma_true_z     4  821.1         799.6          839.3   1147.0
 rma_true_z     5 1067.2         959.3         1159.1   1041.0
 rma_true_z     6 1151.4         819.9         1433.8   3268.8
 rma_true_z     7 1226.4        1264.9         1193.7   1017.5
 rma_true_z     8 1034.2         924.3         1127.9   1646.0
 rma_true_z     9  951.3         900.6          994.5   1181.1
 rma_true_z    10  841.2         752.3          916.9   1213.2
 rma_true_z    11 1226.5        1174.1         1271.2   1244.4
 rma_true_z    12 1255.6        1122.5         1369.1   1387.5
 rma_true_z    13  985.8         896.6         1061.7   1213.8
 rma_true_z    14  870.1         708.7         1007.6   1604.7
 rma_true_z    15 1302.2         917.6         1629.9   2482.8
 rma_true_z    16  994.4         969.8         1015.4   1282.0
 rma_true_z    17 1240.0        1091.5         1366.5   1544.5
 rma_true_z    18 1153.2        1144.5         1160.7   1344.5
 rma_true_z    19 1114.6         911.4         1287.7   1328.6
 rma_true_z    20 1306.7        1079.4         1500.4   1569.5
rma_const_z     1  863.7         460.3         1207.3   1577.3
rma_const_z     2  724.3         475.1          936.5   1227.7
rma_const_z     3  860.0         661.0         1029.5   1507.2
rma_const_z     4  562.6         457.5          652.1   1147.0
rma_const_z     5  708.2         466.8          913.9   1041.0
rma_const_z     6  873.3         445.3         1238.0   3268.8
rma_const_z     7  574.6         429.7          698.1   1017.5
rma_const_z     8  572.2         471.9          657.7   1646.0
rma_const_z     9  703.8         448.1          921.7   1181.1
rma_const_z    10  574.5         458.8          673.1   1213.2
rma_const_z    11  745.1         540.7          919.2   1244.4
rma_const_z    12  717.6         466.1          931.9   1387.5
rma_const_z    13  608.1         425.3          763.9   1213.8
rma_const_z    14  577.4         451.4          684.6   1604.7
rma_const_z    15  884.4         539.4         1178.3   2482.8
rma_const_z    16  558.5         428.9          668.9   1282.0
rma_const_z    17  749.8         489.4          971.6   1544.5
rma_const_z    18  518.8         404.3          616.2   1344.5
rma_const_z    19  616.3         414.9          787.8   1328.6
rma_const_z    20  614.4         453.1          751.9   1569.5

## Failed seeds (seed mean over all parameter sets < 0.5 x median of dr seed means = 427.9)

     method  n_seeds  n_failed failed_seeds
    nominal       20         3      4 18 19
         dr       20         0            -
     oracle       20         0            -
history_mlp       20         0            -
        rma       20         0            -
 rma_true_z       20         0            -
rma_const_z       20         0            -

## Seed-level difference: mean(oracle) - mean(dr)

Unit = one training seed's mean return. `boot_*`: percentile bootstrap over seeds; `t_*`: Welch t-interval (NaN with < 2 seeds).

    condition    diff  boot_lo  boot_hi    t_lo   t_hi  n_treatment  n_control preferred_ci
          all   95.05   -73.79   258.43  -85.84 275.94           20         20       either
 min_gain<0.5  144.58    21.73   268.91   11.34 277.82           20         20       either
min_gain>=0.5   52.85  -175.12   266.72 -188.93 294.64           20         20       either
      nominal -268.42  -734.71   176.75 -752.73 215.88           20         20       either

## Feasibility (best return over ALL methods and seeds < 500)

- infeasible parameter sets: **1 / 50**

Gain features of infeasible vs feasible sets:

      sets  n  min_gain_mean  min_gain_max  mean_gain_mean  mass_mean  friction_mean
infeasible  1           0.34          0.34            0.62       1.03           1.34
  feasible 49           0.56          1.14            0.81       0.98           1.01

Weakest actuator (argmin gain) among infeasible sets (n_total = all sets with that weakest joint):

weakest_actuator  n_infeasible  n_total
     thigh_joint             0       17
       leg_joint             0       16
      foot_joint             1       17

Infeasible sets:

 param_idx  best_return  best_run  min_gain weakest_actuator_name  mean_gain  mass_scale  friction_scale
        10       360.59 dr/seed_7      0.34            foot_joint       0.62        1.03            1.34

## Survival (max episode length 1000)

`length` = steps alive; `fall` = fraction of episodes ending before the time limit; `return_per_step` = return / length (reward rate while alive). Mean over seeds of seed-level means.

     method     condition  n_seeds  return  length  fall  return_per_step
    nominal           all       20  554.07  184.78  0.97             2.65
    nominal  min_gain<0.5       20  331.65  127.29  1.00             2.45
    nominal min_gain>=0.5       20  743.54  233.75  0.94             2.82
    nominal       nominal       20 3389.71  933.49  0.19             3.65
         dr           all       20  982.45  343.20  0.92             2.75
         dr  min_gain<0.5       20  754.48  279.79  0.97             2.62
         dr min_gain>=0.5       20 1176.65  397.22  0.88             2.87
         dr       nominal       20 1891.98  584.70  0.73             3.21
     oracle           all       20 1077.50  378.12  0.88             2.86
     oracle  min_gain<0.5       20  899.06  331.88  0.91             2.71
     oracle min_gain>=0.5       20 1229.51  417.51  0.84             2.98
     oracle       nominal       20 1623.56  491.86  0.89             3.32
history_mlp           all       20  734.83  252.25  0.99             2.80
history_mlp  min_gain<0.5       20  595.47  217.14  1.00             2.67
history_mlp min_gain>=0.5       20  853.54  282.17  0.99             2.91
history_mlp       nominal       20 1308.11  400.04  0.99             3.19
        rma           all       20 1047.62  360.49  0.91             2.90
        rma  min_gain<0.5       20  908.99  333.54  0.92             2.74
        rma min_gain>=0.5       20 1165.70  383.45  0.91             3.04
        rma       nominal       20 1411.63  418.82  0.99             3.34
 rma_true_z           all       20 1119.96  384.19  0.89             2.92
 rma_true_z  min_gain<0.5       20  981.79  361.48  0.89             2.75
 rma_true_z min_gain>=0.5       20 1237.66  403.54  0.89             3.07
 rma_true_z       nominal       20 1491.44  437.26  0.94             3.41
rma_const_z           all       20  680.39  222.93  0.97             2.85
rma_const_z  min_gain<0.5       20  469.40  165.92  1.00             2.71
rma_const_z min_gain>=0.5       20  860.11  271.50  0.95             2.97
rma_const_z       nominal       20 1491.44  437.26  0.94             3.41

Per seed (all parameter sets):

     method  seed  return|all  length|all  fall|all  return_per_step|all
    nominal     1      558.60      203.77      0.98                 2.56
    nominal     2      823.68      247.64      0.91                 2.93
    nominal     3      591.50      186.28      0.98                 2.91
    nominal     4      294.85      101.55      1.00                 2.13
    nominal     5      766.94      230.64      0.94                 2.94
    nominal     6      490.36      168.30      0.98                 2.58
    nominal     7      544.97      176.25      0.99                 2.91
    nominal     8      590.15      191.01      0.95                 2.69
    nominal     9      796.86      241.33      0.92                 2.96
    nominal    10      657.52      217.48      0.90                 2.70
    nominal    11      750.63      248.35      0.89                 2.60
    nominal    12      454.73      161.93      0.98                 2.53
    nominal    13      480.00      171.98      1.00                 2.66
    nominal    14      509.92      181.92      0.98                 2.60
    nominal    15      529.59      184.73      0.96                 2.64
    nominal    16      720.54      235.26      0.96                 2.82
    nominal    17      448.30      153.08      1.00                 2.73
    nominal    18      403.02      149.54      1.00                 2.55
    nominal    19      234.09       90.04      1.00                 1.95
    nominal    20      435.17      154.55      0.98                 2.59
         dr     1      810.56      285.98      1.00                 2.75
         dr     2      873.55      287.82      0.97                 2.80
         dr     3     1107.51      403.32      0.89                 2.67
         dr     4      527.91      185.84      1.00                 2.78
         dr     5      838.05      279.86      0.93                 2.82
         dr     6      783.86      285.43      0.99                 2.63
         dr     7     1085.75      374.96      0.98                 2.80
         dr     8      836.87      300.90      0.95                 2.65
         dr     9      691.41      231.99      1.00                 2.92
         dr    10     1230.40      436.37      0.98                 2.74
         dr    11     1743.27      597.90      0.62                 2.82
         dr    12      706.73      241.02      1.00                 2.78
         dr    13      494.41      165.14      1.00                 2.89
         dr    14     1139.91      410.54      0.94                 2.69
         dr    15      568.93      196.99      0.99                 2.76
         dr    16     1474.88      531.32      0.80                 2.72
         dr    17     1544.71      527.85      0.66                 2.77
         dr    18      627.81      231.23      1.00                 2.59
         dr    19     1231.21      414.26      0.88                 2.79
         dr    20     1331.35      475.36      0.88                 2.74
     oracle     1     1023.72      362.88      0.90                 2.88
     oracle     2     1141.80      409.11      0.82                 2.80
     oracle     3     1136.71      406.24      0.82                 2.90
     oracle     4     1105.92      401.88      0.83                 2.84
     oracle     5      934.42      341.62      0.89                 2.80
     oracle     6     1367.38      461.90      0.80                 2.92
     oracle     7     1440.09      495.44      0.75                 2.88
     oracle     8      973.08      341.57      0.95                 2.74
     oracle     9     1160.10      409.71      0.89                 2.87
     oracle    10      940.54      355.64      0.90                 2.60
     oracle    11      898.40      317.39      0.93                 2.94
     oracle    12     1319.99      458.27      0.72                 2.80
     oracle    13     1137.89      387.65      0.88                 2.97
     oracle    14      897.87      315.61      0.94                 2.77
     oracle    15      922.16      311.53      0.93                 2.94
     oracle    16     1055.96      355.54      0.94                 2.96
     oracle    17     1066.64      375.83      0.87                 2.90
     oracle    18      889.11      312.72      0.93                 2.83
     oracle    19     1157.23      418.05      0.85                 2.80
     oracle    20      981.09      323.83      0.96                 3.00
history_mlp     1      844.78      294.83      0.98                 2.70
history_mlp     2      656.19      226.56      1.00                 2.83
history_mlp     3      810.73      280.03      0.98                 2.73
history_mlp     4      749.25      247.83      0.99                 2.88
history_mlp     5      635.46      209.71      1.00                 2.88
history_mlp     6      723.39      235.89      1.00                 2.92
history_mlp     7      735.58      247.58      1.00                 2.82
history_mlp     8      812.14      283.91      0.97                 2.74
history_mlp     9      658.87      224.02      1.00                 2.86
history_mlp    10      802.77      277.23      0.99                 2.79
history_mlp    11      832.40      282.59      1.00                 2.85
history_mlp    12      783.20      271.49      0.98                 2.80
history_mlp    13      617.73      215.98      1.00                 2.78
history_mlp    14      732.31      268.62      1.00                 2.64
history_mlp    15      697.24      244.81      1.00                 2.79
history_mlp    16      726.48      253.89      1.00                 2.77
history_mlp    17      677.37      233.85      1.00                 2.80
history_mlp    18      814.41      261.99      0.99                 2.92
history_mlp    19      572.80      203.04      1.00                 2.74
history_mlp    20      813.49      281.23      0.99                 2.77
        rma     1     1320.23      450.21      0.81                 2.99
        rma     2     1061.80      376.65      0.93                 2.83
        rma     3     1118.11      374.65      0.89                 2.97
        rma     4      800.67      275.71      0.97                 2.87
        rma     5      940.77      321.19      0.96                 2.88
        rma     6     1047.61      350.62      0.91                 2.91
        rma     7     1063.84      371.85      0.93                 2.96
        rma     8      896.42      301.55      0.98                 2.95
        rma     9      842.72      292.89      0.98                 2.86
        rma    10      778.65      273.93      1.00                 2.84
        rma    11     1215.94      423.84      0.85                 2.92
        rma    12     1116.61      382.92      0.88                 2.93
        rma    13     1024.18      356.61      0.90                 2.89
        rma    14     1016.49      340.29      0.96                 2.92
        rma    15     1143.47      371.85      0.93                 2.90
        rma    16     1017.06      356.40      0.93                 2.87
        rma    17     1204.91      421.76      0.83                 2.93
        rma    18     1046.53      369.04      0.88                 2.82
        rma    19     1138.78      402.19      0.86                 2.89
        rma    20     1157.52      395.73      0.89                 2.92
 rma_true_z     1     1474.56      491.11      0.73                 3.05
 rma_true_z     2     1158.06      414.45      0.87                 2.86
 rma_true_z     3     1224.50      399.74      0.94                 2.98
 rma_true_z     4      821.05      284.80      0.97                 2.90
 rma_true_z     5     1067.22      365.58      0.92                 2.93
 rma_true_z     6     1151.41      375.18      0.91                 2.98
 rma_true_z     7     1226.45      434.51      0.86                 2.94
 rma_true_z     8     1034.24      343.04      0.95                 2.98
 rma_true_z     9      951.31      338.65      0.95                 2.86
 rma_true_z    10      841.18      294.71      0.96                 2.89
 rma_true_z    11     1226.52      430.67      0.84                 2.93
 rma_true_z    12     1255.65      420.47      0.85                 3.01
 rma_true_z    13      985.76      342.93      0.92                 2.89
 rma_true_z    14      870.12      295.36      0.96                 2.84
 rma_true_z    15     1302.20      424.67      0.83                 2.89
 rma_true_z    16      994.44      348.88      0.96                 2.88
 rma_true_z    17     1240.02      438.86      0.79                 2.93
 rma_true_z    18     1153.24      400.50      0.88                 2.87
 rma_true_z    19     1114.59      395.96      0.88                 2.88
 rma_true_z    20     1306.70      443.72      0.86                 2.95
rma_const_z     1      863.72      266.96      0.92                 2.92
rma_const_z     2      724.26      236.93      0.95                 2.88
rma_const_z     3      860.00      270.73      0.92                 2.94
rma_const_z     4      562.55      189.97      1.00                 2.84
rma_const_z     5      708.25      232.53      0.96                 2.84
rma_const_z     6      873.33      283.24      0.90                 2.86
rma_const_z     7      574.63      189.76      1.00                 2.91
rma_const_z     8      572.23      189.91      1.00                 2.87
rma_const_z     9      703.85      238.77      0.99                 2.78
rma_const_z    10      574.51      193.01      1.00                 2.83
rma_const_z    11      745.10      239.17      0.98                 2.90
rma_const_z    12      717.65      228.69      0.97                 2.95
rma_const_z    13      608.13      203.78      0.99                 2.83
rma_const_z    14      577.35      195.38      0.96                 2.70
rma_const_z    15      884.38      288.71      0.90                 2.80
rma_const_z    16      558.46      191.43      1.00                 2.78
rma_const_z    17      749.80      240.49      0.96                 2.92
rma_const_z    18      518.76      173.65      1.00                 2.75
rma_const_z    19      616.30      204.32      0.98                 2.85
rma_const_z    20      614.44      201.24      1.00                 2.90

Seed-level difference oracle - dr (Welch t):

    condition          metric    diff    t_lo   t_hi  n_treatment  n_control
          all          return   95.05  -85.84 275.94           20         20
          all          length   34.92  -28.28  98.11           20         20
          all            fall   -0.05   -0.11   0.01           20         20
          all return_per_step    0.10    0.05   0.16           20         20
 min_gain<0.5          return  144.58   11.34 277.82           20         20
 min_gain<0.5          length   52.09    1.46 102.72           20         20
 min_gain<0.5            fall   -0.06   -0.09  -0.02           20         20
 min_gain<0.5 return_per_step    0.09    0.03   0.14           20         20
min_gain>=0.5          return   52.85 -188.93 294.64           20         20
min_gain>=0.5          length   20.29  -61.18 101.75           20         20
min_gain>=0.5            fall   -0.04   -0.13   0.05           20         20
min_gain>=0.5 return_per_step    0.11    0.05   0.18           20         20
      nominal          return -268.42 -752.73 215.88           20         20
      nominal          length  -92.85 -238.87  53.17           20         20
      nominal            fall    0.15   -0.07   0.37           20         20
      nominal return_per_step    0.11    0.03   0.19           20         20

Reading: a large `length` gain with an unchanged `return_per_step` means the advantage comes from falling less; an unchanged `length` with a higher `return_per_step` means running faster while alive.

## Convergence (training curves, stochastic policy)

`slope_per_1M`: least-squares slope of the training episodic return over the last 20% of steps (return per 1M steps), t-interval over seeds. `tail_diff`: mean of the last 10% minus the 10% before it.

     method  n_seeds  final_return(last10%)  slope_per_1M  slope_t_lo  slope_t_hi  slope_rel_%_per_1M  seeds_slope>0  tail_diff(last10%-prev10%)  tail_t_lo  tail_t_hi
    nominal       20                2994.09        456.01      174.30      737.71               15.23             17                       81.80      19.43     144.18
         dr       20                1007.31         26.05     -167.73      219.83                2.59             11                       13.39     -24.55      51.33
     oracle       20                1116.53        264.63       72.15      457.11               23.70             17                       52.50      11.62      93.39
history_mlp       20                 748.18         21.99      -65.49      109.48                2.94             12                       -0.79     -19.06      17.49
        rma       20                1076.70         49.92     -168.57      268.42                4.64              8                       -6.10     -43.68      31.47
 rma_true_z        0                    NaN           NaN         NaN         NaN                 NaN              0                         NaN        NaN        NaN
rma_const_z        0                    NaN           NaN         NaN         NaN                 NaN              0                         NaN        NaN        NaN

## Phase-2 comparisons (all parameter sets; seed-level)

`welch_*`: Welch t-interval over independent seeds. `paired_*`: paired t-interval over seeds, only for rma_true_z / rma_const_z vs rma, which are evaluations of the SAME trained models (same seeds, same parameter sets, same episode seeds).

                  pair          metric    diff  welch_lo  welch_hi  n_treatment  n_control  paired_lo  paired_hi
       rma-history_mlp          return  312.79    238.77    386.80           20         20        NaN        NaN
       rma-history_mlp          length  108.24     82.73    133.75           20         20        NaN        NaN
       rma-history_mlp            fall   -0.08     -0.11     -0.05           20         20        NaN        NaN
       rma-history_mlp return_per_step    0.10      0.06      0.14           20         20        NaN        NaN
        history_mlp-dr          return -247.62   -419.01    -76.24           20         20        NaN        NaN
        history_mlp-dr          length  -90.95   -151.13    -30.77           20         20        NaN        NaN
        history_mlp-dr            fall    0.07      0.02      0.12           20         20        NaN        NaN
        history_mlp-dr return_per_step    0.05     -0.00      0.09           20         20        NaN        NaN
                rma-dr          return   65.16   -112.93    243.25           20         20        NaN        NaN
                rma-dr          length   17.29    -45.13     79.71           20         20        NaN        NaN
                rma-dr            fall   -0.01     -0.07      0.05           20         20        NaN        NaN
                rma-dr return_per_step    0.15      0.10      0.19           20         20        NaN        NaN
            oracle-rma          return   29.89    -66.78    126.56           20         20        NaN        NaN
            oracle-rma          length   17.63    -15.27     50.52           20         20        NaN        NaN
            oracle-rma            fall   -0.04     -0.08      0.00           20         20        NaN        NaN
            oracle-rma return_per_step   -0.04     -0.09      0.00           20         20        NaN        NaN
        rma_true_z-rma          return   72.35    -28.73    173.42           20         20      33.40     111.29
        rma_true_z-rma          length   23.70     -9.98     57.37           20         20      11.24      36.15
        rma_true_z-rma            fall   -0.02     -0.06      0.02           20         20      -0.04      -0.00
        rma_true_z-rma return_per_step    0.02     -0.01      0.05           20         20       0.00       0.04
rma_true_z-rma_const_z          return  439.57    344.16    534.99           20         20     375.34     503.81
rma_true_z-rma_const_z          length  161.26    131.15    191.37           20         20     137.35     185.16
rma_true_z-rma_const_z            fall   -0.08     -0.11     -0.04           20         20      -0.11      -0.05
rma_true_z-rma_const_z return_per_step    0.07      0.03      0.11           20         20       0.05       0.09

## History ablation (return; paired t over seeds; from scripts/diagnose/history_ablation.py)

`normal - zero` > 0 means the policy benefits from its history; `normal - shuffled` > 0 means it reads the history (a mismatched history hurts).

     method metric        comparison  mean_diff  paired_t_lo  paired_t_hi  seeds_normal_better  n_seeds
history_mlp return     normal - zero      -3.33      -103.36        96.71                    9       20
history_mlp return normal - shuffled     155.09       123.59       186.60                   20       20

## RMA: z_hat estimation error vs. step within episode (train-range eval sets)

Per seed: mean over parameter sets and episodes alive at step t; then over seeds. Later steps average over fewer episodes (falls end episodes early).

  t  z_mse_mean_over_seeds  seed_min  seed_max  n_seeds
  0                   1.30      0.85      2.00       20
 10                   0.69      0.44      1.28       20
 25                   0.30      0.06      0.48       20
 50                   0.33      0.06      0.70       20
100                   0.22      0.05      0.43       20
200                   0.29      0.11      0.61       20
500                   0.25      0.07      0.55       20
999                   0.22      0.06      0.60       19

### Per dimension

z is an 8-d latent (z = mu(e)); its dimensions are not the physical parameters. Physical errors use a linear probe e ~= A z + b fitted on each trained mu (see eval/zdiag.py): `zhat_decoded_sq_err` = (A z_hat + b - e)^2, `probe_floor_sq_err` = (A z + b - e)^2 (what the probe loses even with the true z). A low probe R^2 means mu does not (linearly) encode that parameter. Units: normalized e (training range -> [-1, 1]).

           param  zhat_decoded_sq_err  probe_floor_sq_err  probe_r2_mean_over_seeds
gain_thigh_joint               0.1133              0.0040                    0.9883
  gain_leg_joint               0.1081              0.0032                    0.9885
 gain_foot_joint               0.0343              0.0020                    0.9933
            mass               0.2612              0.0030                    0.9886
        friction               0.0575              0.0018                    0.9931

latent_dim  sq_err
        z0  0.2502
        z1  0.2554
        z2  0.2974
        z3  0.3036
        z4  0.3350
        z5  0.3031
        z6  0.3330
        z7  0.2587

By step within episode (mean over seeds): `zhat_error_by_t_dim.csv`, `zhat_error_by_t_physical.png`.

## Split by weakest actuator gain (threshold 0.5), IQM

Method rows: IQM with rliable CI. Difference row: IQM difference with paired bootstrap CI.

        group  n_param_sets         row   value  ci_low  ci_high    mean
 min_gain<0.5            23     nominal  314.14  307.39   320.20  331.65
 min_gain<0.5            23          dr  610.61  583.79   638.75  754.48
 min_gain<0.5            23      oracle  703.77  678.13   732.21  899.06
 min_gain<0.5            23 history_mlp  518.16  498.00   537.86  595.47
 min_gain<0.5            23         rma  756.05  730.27   784.76  908.99
 min_gain<0.5            23  rma_true_z  785.56  756.71   818.07  981.79
 min_gain<0.5            23 rma_const_z  360.19  355.54   364.67  469.40
 min_gain<0.5            23   oracle-dr   93.16  -32.38   244.84     NaN
min_gain>=0.5            27     nominal  438.43  424.28   454.48  743.54
min_gain>=0.5            27          dr  913.84  861.29   972.32 1176.65
min_gain>=0.5            27      oracle 1007.53  965.26  1062.18 1229.51
min_gain>=0.5            27 history_mlp  762.38  731.29   796.81  853.54
min_gain>=0.5            27         rma 1017.20  981.49  1058.04 1165.70
min_gain>=0.5            27  rma_true_z 1061.54 1020.50  1102.02 1237.66
min_gain>=0.5            27 rma_const_z  613.89  593.26   634.74  860.11
min_gain>=0.5            27   oracle-dr   93.70 -181.71   380.18     NaN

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

