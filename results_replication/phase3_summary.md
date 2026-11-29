# Phase 3 evaluation summary (auto-generated from per-run CSVs)

Methods with results: nominal, dr, oracle, history_mlp, rma, rma_true_z, hmlp_frozen. Unit = training seed (episodes averaged within a seed). `welch_*`: Welch t over seeds; `paired_*`: paired t over seeds (same models).
### Design and multiple comparisons

- episodes per condition per seed: extrapolation [10]; mid-episode change T0=150: 10, T0=300: 10
- seeds per method: {'dr': 20, 'history_mlp': 20, 'hmlp_frozen': 20, 'nominal': 20, 'oracle': 20, 'rma': 20, 'rma_true_z': 20}
- extrapolation conditions: 11; change conditions per T0: 150, 300
- **number of pairwise intervals in this report: 468** (extrapolation 198, mid-episode change 270). Each is an unadjusted 95% interval, so about 23 of them are expected to exclude 0 by chance even if no method differs. Treat individual 'significant' cells as exploratory; confirm key claims with a pre-specified comparison (or a multiplicity correction such as Holm) and more seeds.


## (a) Extrapolation: mean return over seeds

           condition     nominal          dr      oracle  history_mlp         rma  rma_true_z  hmlp_frozen
             nominal 3412.314595 1846.837213 1665.448632  1215.575813 1425.367582 1512.044533  1466.094323
gain_thigh_joint=0.1  444.636018 1144.392760  751.886305   790.984454  642.679458  819.731401   730.309922
gain_thigh_joint=0.2  841.605175 1218.725396 1315.755298  1061.917193 1355.153440 1237.311425  1095.439392
  gain_leg_joint=0.1  532.512508  717.218913  706.966965   656.993546  799.608759 1152.300011   701.074535
  gain_leg_joint=0.2  694.505867 1307.287202 1122.855709   856.555789 1378.970023 1422.209059  1036.177011
 gain_foot_joint=0.1  203.748751  231.051942  265.144560   231.426168  246.712141  256.641443   235.089739
 gain_foot_joint=0.2  217.492209  261.631852  329.647533   248.344136  282.008909  293.503773   271.695327
            mass=0.5  559.495434 1358.923337 1298.220538   475.475249 1007.497663 1439.319443  1022.164852
            mass=1.5  496.822755 1570.214639 1508.991762  1466.955776 1869.123033 1730.114163  1444.111420
        friction=0.3  252.331414  841.173151  760.294411   501.837146  714.971779  808.868702   604.128605
        friction=2.0  245.401423  284.733475  266.581441   280.697341  265.879989  282.956272   270.329661

Fall rate:

           condition  nominal    dr  oracle  history_mlp   rma  rma_true_z  hmlp_frozen
             nominal    0.160 0.765   0.860        1.000 0.985       0.950        0.955
gain_thigh_joint=0.1    0.960 0.880   0.995        0.980 0.985       1.000        1.000
gain_thigh_joint=0.2    0.850 0.980   0.905        0.985 0.930       0.950        0.990
  gain_leg_joint=0.1    0.995 0.980   0.995        1.000 0.995       0.965        0.975
  gain_leg_joint=0.2    0.950 0.935   0.975        0.985 0.930       0.890        0.930
 gain_foot_joint=0.1    1.000 1.000   1.000        1.000 1.000       1.000        1.000
 gain_foot_joint=0.2    1.000 1.000   0.950        1.000 1.000       1.000        1.000
            mass=0.5    0.950 0.895   0.945        1.000 0.990       0.950        0.975
            mass=1.5    1.000 0.790   0.830        0.900 0.740       0.740        0.855
        friction=0.3    1.000 0.920   1.000        1.000 1.000       0.995        1.000
        friction=2.0    1.000 1.000   1.000        1.000 1.000       1.000        1.000

Pairwise (return), Welch over seeds:

           condition                    pair metric        diff     welch_lo    welch_hi  n_a  n_b   paired_lo  paired_hi
        friction=0.3               oracle-dr return  -80.878739  -408.466125  246.708647   20   20         NaN        NaN
        friction=0.3          history_mlp-dr return -339.336005  -652.591584  -26.080426   20   20         NaN        NaN
        friction=0.3                  rma-dr return -126.201372  -449.384226  196.981482   20   20         NaN        NaN
        friction=0.3         rma-history_mlp return  213.134633    98.989829  327.279438   20   20         NaN        NaN
        friction=0.3              oracle-rma return   45.322632  -108.967223  199.612488   20   20         NaN        NaN
        friction=0.3          rma_true_z-rma return   93.896923   -92.581253  280.375098   20   20  -56.968427 244.762272
        friction=0.3          hmlp_frozen-dr return -237.044546  -577.612771  103.523680   20   20         NaN        NaN
        friction=0.3 hmlp_frozen-history_mlp return  102.291459   -62.317825  266.900743   20   20         NaN        NaN
        friction=0.3         rma-hmlp_frozen return  110.843174   -73.510816  295.197164   20   20         NaN        NaN
        friction=2.0               oracle-dr return  -18.152034   -37.176972    0.872903   20   20         NaN        NaN
        friction=2.0          history_mlp-dr return   -4.036135   -18.437762   10.365492   20   20         NaN        NaN
        friction=2.0                  rma-dr return  -18.853486   -41.940085    4.233112   20   20         NaN        NaN
        friction=2.0         rma-history_mlp return  -14.817352   -37.401229    7.766526   20   20         NaN        NaN
        friction=2.0              oracle-rma return    0.701452   -24.816636   26.219540   20   20         NaN        NaN
        friction=2.0          rma_true_z-rma return   17.076283    -4.130803   38.283369   20   20   -2.958945  37.111511
        friction=2.0          hmlp_frozen-dr return  -14.403815   -39.331222   10.523593   20   20         NaN        NaN
        friction=2.0 hmlp_frozen-history_mlp return  -10.367680   -34.837365   14.102005   20   20         NaN        NaN
        friction=2.0         rma-hmlp_frozen return   -4.449672   -34.382354   25.483011   20   20         NaN        NaN
 gain_foot_joint=0.1               oracle-dr return   34.092618    20.902950   47.282286   20   20         NaN        NaN
 gain_foot_joint=0.1          history_mlp-dr return    0.374226   -10.197635   10.946088   20   20         NaN        NaN
 gain_foot_joint=0.1                  rma-dr return   15.660199     5.115615   26.204784   20   20         NaN        NaN
 gain_foot_joint=0.1         rma-history_mlp return   15.285973     8.128712   22.443234   20   20         NaN        NaN
 gain_foot_joint=0.1              oracle-rma return   18.432419     7.575394   29.289444   20   20         NaN        NaN
 gain_foot_joint=0.1          rma_true_z-rma return    9.929302     0.459300   19.399304   20   20    0.852642  19.005961
 gain_foot_joint=0.1          hmlp_frozen-dr return    4.037797    -6.940655   15.016250   20   20         NaN        NaN
 gain_foot_joint=0.1 hmlp_frozen-history_mlp return    3.663571    -4.175468   11.502610   20   20         NaN        NaN
 gain_foot_joint=0.1         rma-hmlp_frozen return   11.622402     3.822961   19.421843   20   20         NaN        NaN
 gain_foot_joint=0.2               oracle-dr return   68.015681   -14.882119  150.913481   20   20         NaN        NaN
 gain_foot_joint=0.2          history_mlp-dr return  -13.287715   -33.069086    6.493656   20   20         NaN        NaN
 gain_foot_joint=0.2                  rma-dr return   20.377057     0.695647   40.058468   20   20         NaN        NaN
 gain_foot_joint=0.2         rma-history_mlp return   33.664772    18.988355   48.341190   20   20         NaN        NaN
 gain_foot_joint=0.2              oracle-rma return   47.638624   -34.429803  129.707051   20   20         NaN        NaN
 gain_foot_joint=0.2          rma_true_z-rma return   11.494864    -7.010816   30.000544   20   20   -5.105125  28.094852
 gain_foot_joint=0.2          hmlp_frozen-dr return   10.063476   -11.904714   32.031666   20   20         NaN        NaN
 gain_foot_joint=0.2 hmlp_frozen-history_mlp return   23.351191     5.548857   41.153525   20   20         NaN        NaN
 gain_foot_joint=0.2         rma-hmlp_frozen return   10.313581    -7.374718   28.001880   20   20         NaN        NaN
  gain_leg_joint=0.1               oracle-dr return  -10.251948  -333.714707  313.210811   20   20         NaN        NaN
  gain_leg_joint=0.1          history_mlp-dr return  -60.225367  -373.603756  253.153022   20   20         NaN        NaN
  gain_leg_joint=0.1                  rma-dr return   82.389846  -233.797070  398.576763   20   20         NaN        NaN
  gain_leg_joint=0.1         rma-history_mlp return  142.615213   -96.847196  382.077623   20   20         NaN        NaN
  gain_leg_joint=0.1              oracle-rma return  -92.641794  -346.016016  160.732428   20   20         NaN        NaN
  gain_leg_joint=0.1          rma_true_z-rma return  352.691252    52.671119  652.711385   20   20  163.267018 542.115485
  gain_leg_joint=0.1          hmlp_frozen-dr return  -16.144378  -404.199158  371.910402   20   20         NaN        NaN
  gain_leg_joint=0.1 hmlp_frozen-history_mlp return   44.080989  -288.617225  376.779203   20   20         NaN        NaN
  gain_leg_joint=0.1         rma-hmlp_frozen return   98.534224  -236.774680  433.843128   20   20         NaN        NaN
  gain_leg_joint=0.2               oracle-dr return -184.431493  -602.986319  234.123332   20   20         NaN        NaN
  gain_leg_joint=0.2          history_mlp-dr return -450.731414  -808.324787  -93.138040   20   20         NaN        NaN
  gain_leg_joint=0.2                  rma-dr return   71.682820  -343.725519  487.091159   20   20         NaN        NaN
  gain_leg_joint=0.2         rma-history_mlp return  522.414234   202.218558  842.609909   20   20         NaN        NaN
  gain_leg_joint=0.2              oracle-rma return -256.114314  -644.595211  132.366584   20   20         NaN        NaN
  gain_leg_joint=0.2          rma_true_z-rma return   43.239036  -369.720167  456.198239   20   20 -273.169447 359.647519
  gain_leg_joint=0.2          hmlp_frozen-dr return -271.110191  -725.741486  183.521103   20   20         NaN        NaN
  gain_leg_joint=0.2 hmlp_frozen-history_mlp return  179.621222  -192.744417  551.986861   20   20         NaN        NaN
  gain_leg_joint=0.2         rma-hmlp_frozen return  342.793012   -84.967898  770.553921   20   20         NaN        NaN
gain_thigh_joint=0.1               oracle-dr return -392.506456  -907.523753  122.510842   20   20         NaN        NaN
gain_thigh_joint=0.1          history_mlp-dr return -353.408306  -886.463086  179.646474   20   20         NaN        NaN
gain_thigh_joint=0.1                  rma-dr return -501.713303 -1016.851023   13.424418   20   20         NaN        NaN
gain_thigh_joint=0.1         rma-history_mlp return -148.304996  -508.669089  212.059096   20   20         NaN        NaN
gain_thigh_joint=0.1              oracle-rma return  109.206847  -220.791851  439.205545   20   20         NaN        NaN
gain_thigh_joint=0.1          rma_true_z-rma return  177.051944  -113.853939  467.957826   20   20  -51.730891 405.834779
gain_thigh_joint=0.1          hmlp_frozen-dr return -414.082838  -925.973791   97.808115   20   20         NaN        NaN
gain_thigh_joint=0.1 hmlp_frozen-history_mlp return  -60.674532  -415.966850  294.617787   20   20         NaN        NaN
gain_thigh_joint=0.1         rma-hmlp_frozen return  -87.630465  -412.164477  236.903548   20   20         NaN        NaN
gain_thigh_joint=0.2               oracle-dr return   97.029902  -355.295190  549.354995   20   20         NaN        NaN
gain_thigh_joint=0.2          history_mlp-dr return -156.808203  -525.100549  211.484143   20   20         NaN        NaN
gain_thigh_joint=0.2                  rma-dr return  136.428044  -266.536178  539.392265   20   20         NaN        NaN
gain_thigh_joint=0.2         rma-history_mlp return  293.236247  -109.911808  696.384301   20   20         NaN        NaN
gain_thigh_joint=0.2              oracle-rma return  -39.398141  -519.188298  440.392016   20   20         NaN        NaN
gain_thigh_joint=0.2          rma_true_z-rma return -117.842014  -532.560191  296.876162   20   20 -305.339630  69.655601
gain_thigh_joint=0.2          hmlp_frozen-dr return -123.286004  -456.759384  210.187376   20   20         NaN        NaN
gain_thigh_joint=0.2 hmlp_frozen-history_mlp return   33.522199  -300.184537  367.228936   20   20         NaN        NaN
gain_thigh_joint=0.2         rma-hmlp_frozen return  259.714047  -112.727501  632.155596   20   20         NaN        NaN
            mass=0.5               oracle-dr return  -60.702799  -569.148649  447.743050   20   20         NaN        NaN
            mass=0.5          history_mlp-dr return -883.448089 -1339.130050 -427.766127   20   20         NaN        NaN
            mass=0.5                  rma-dr return -351.425675  -846.622759  143.771410   20   20         NaN        NaN
            mass=0.5         rma-history_mlp return  532.022414   266.147992  797.896836   20   20         NaN        NaN
            mass=0.5              oracle-rma return  290.722875   -65.161383  646.607133   20   20         NaN        NaN
            mass=0.5          rma_true_z-rma return  431.821780   -24.383973  888.027533   20   20   67.446789 796.196771
            mass=0.5          hmlp_frozen-dr return -336.758485  -876.188087  202.671117   20   20         NaN        NaN
            mass=0.5 hmlp_frozen-history_mlp return  546.689604   196.488971  896.890236   20   20         NaN        NaN
            mass=0.5         rma-hmlp_frozen return  -14.667189  -417.071756  387.737377   20   20         NaN        NaN
            mass=1.5               oracle-dr return  -61.222877  -573.521798  451.076044   20   20         NaN        NaN
            mass=1.5          history_mlp-dr return -103.258863  -560.512615  353.994890   20   20         NaN        NaN
            mass=1.5                  rma-dr return  298.908394  -210.690084  808.506873   20   20         NaN        NaN
            mass=1.5         rma-history_mlp return  402.167257   -14.558064  818.892577   20   20         NaN        NaN
            mass=1.5              oracle-rma return -360.131271  -837.769686  117.507145   20   20         NaN        NaN
            mass=1.5          rma_true_z-rma return -139.008870  -622.185492  344.167753   20   20 -528.776603 250.758863
            mass=1.5          hmlp_frozen-dr return -126.103219  -630.843448  378.637010   20   20         NaN        NaN
            mass=1.5 hmlp_frozen-history_mlp return  -22.844356  -433.287500  387.598788   20   20         NaN        NaN
            mass=1.5         rma-hmlp_frozen return  425.011613   -44.356078  894.379304   20   20         NaN        NaN
             nominal               oracle-dr return -181.388581  -650.113085  287.335924   20   20         NaN        NaN
             nominal          history_mlp-dr return -631.261400 -1059.931363 -202.591436   20   20         NaN        NaN
             nominal                  rma-dr return -421.469631  -846.689487    3.750225   20   20         NaN        NaN
             nominal         rma-history_mlp return  209.791769   -21.274796  440.858333   20   20         NaN        NaN
             nominal              oracle-rma return  240.081050   -66.760073  546.922174   20   20         NaN        NaN
             nominal          rma_true_z-rma return   86.676951  -211.142916  384.496819   20   20 -186.045531 359.399434
             nominal          hmlp_frozen-dr return -380.742890  -837.947957   76.462176   20   20         NaN        NaN
             nominal hmlp_frozen-history_mlp return  250.518509   -41.727565  542.764583   20   20         NaN        NaN
             nominal         rma-hmlp_frozen return  -40.726741  -327.450638  245.997156   20   20         NaN        NaN

## (b) Mid-episode change: T0 = 150, gain -> 0.3 (10 episodes per condition per seed)

Only episodes that were still alive at T0 count (`reached_frac`, `n_eps_reached`: fraction / total number over seeds). Each change episode is paired with a no-change CONTROL episode (same seed, identical up to T0 -- checked): `d_survival_after` / `d_return_after` = steps survived / return collected after T0, change minus control (negative = the change hurt). `fell_within`: fell within 200 steps after T0 with the change; `control_fell_within`: the same without the change.

Reward-rate metrics as originally specified (`drop` = mean reward over [T0-50, T0) minus over [T0, T0+100); `recovered` / `recovery_time_median` = a 25-step rolling mean after T0 reaching 90% of the pre-change rate) are reported too, but on Hopper they are close to uninformative: the per-step reward often does not decrease after the change (the robot falls rather than slows down), so nearly every episode 'recovers' in the minimum 25 steps.

           condition      method  reached_frac  d_survival_after  d_return_after  fell_within  control_fell_within      drop  fall_after  recovered  recovery_time_median  n_eps_reached
 foot_joint->0.3@150          dr         1.000       -340.235000    -1246.942274     1.000000             0.185000 -0.742462    1.000000   1.000000             25.000000            200
 foot_joint->0.3@150 history_mlp         0.840       -201.377500     -767.637746     1.000000             0.399861 -0.621662    1.000000   0.985000             25.000000            168
 foot_joint->0.3@150 hmlp_frozen         0.930       -250.345357     -925.654741     1.000000             0.195000 -0.756318    1.000000   1.000000             25.000000            186
 foot_joint->0.3@150     nominal         1.000       -717.630000    -2719.653425     1.000000             0.000000 -0.373620    1.000000   1.000000             25.000000            200
 foot_joint->0.3@150      oracle         1.000       -284.030000    -1031.523464     1.000000             0.200000 -0.344562    1.000000   1.000000             25.000000            200
 foot_joint->0.3@150         rma         0.985       -191.538056     -761.477825     1.000000             0.351667 -0.473938    1.000000   1.000000             25.000000            197
 foot_joint->0.3@150  rma_true_z         1.000       -219.030000     -856.810579     1.000000             0.260000 -0.428164    1.000000   1.000000             25.000000            200
  leg_joint->0.3@150          dr         0.995          7.057778      -21.124518     0.230000             0.190000 -0.635691    0.783333   1.000000             25.000000            199
  leg_joint->0.3@150 history_mlp         0.835          1.102639      -11.872256     0.453333             0.407083 -0.493380    0.994444   1.000000             25.500000            167
  leg_joint->0.3@150 hmlp_frozen         0.945        -24.897143     -108.999409     0.295000             0.210000 -0.616340    0.930000   0.983333             25.000000            189
  leg_joint->0.3@150     nominal         1.000       -656.940000    -2493.421692     0.870000             0.005000 -0.101215    0.965000   0.710000             25.566667            200
  leg_joint->0.3@150      oracle         1.000        -57.385000     -183.158511     0.260000             0.170000 -0.316867    0.960000   1.000000             25.000000            200
  leg_joint->0.3@150         rma         0.985         -8.439722      -51.548094     0.479722             0.345000 -0.471127    0.920000   1.000000             25.000000            197
  leg_joint->0.3@150  rma_true_z         1.000          7.545000       -4.667912     0.430000             0.255000 -0.402594    0.925000   0.995000             25.000000            200
thigh_joint->0.3@150          dr         0.990          9.816667       33.470432     0.230000             0.195000 -0.650164    0.766111   1.000000             25.000000            198
thigh_joint->0.3@150 history_mlp         0.905         -6.088889      -26.690418     0.412222             0.408889 -0.489192    0.990000   0.990000             25.000000            181
thigh_joint->0.3@150 hmlp_frozen         0.915         -8.177897      -26.060015     0.205000             0.195000 -0.602716    0.965000   0.987500             25.000000            183
thigh_joint->0.3@150     nominal         1.000       -348.865000    -1322.045675     0.410000             0.005000 -0.314876    0.635000   0.915000             25.157895            200
thigh_joint->0.3@150      oracle         1.000        -27.785000      -90.311948     0.330000             0.200000 -0.340833    0.900000   1.000000             25.000000            200
thigh_joint->0.3@150         rma         0.975         35.775179       98.450831     0.382857             0.322143 -0.463859    0.920000   1.000000             25.000000            195
thigh_joint->0.3@150  rma_true_z         1.000        -22.450000      -84.273622     0.300000             0.225000 -0.415573    0.960000   1.000000             25.000000            200

Pairwise, Welch over seeds:

           condition                    pair           metric        diff    welch_lo   welch_hi  n_a  n_b   paired_lo  paired_hi
 foot_joint->0.3@150               oracle-dr d_survival_after   56.205000  -84.897947 197.307947   20   20         NaN        NaN
 foot_joint->0.3@150               oracle-dr   d_return_after  215.418809 -260.826428 691.664047   20   20         NaN        NaN
 foot_joint->0.3@150               oracle-dr      fell_within    0.000000    0.000000   0.000000   20   20         NaN        NaN
 foot_joint->0.3@150               oracle-dr             drop    0.397901    0.257975   0.537826   20   20         NaN        NaN
 foot_joint->0.3@150               oracle-dr        recovered    0.000000    0.000000   0.000000   20   20         NaN        NaN
 foot_joint->0.3@150          history_mlp-dr d_survival_after  138.857500   10.634302 267.080698   20   20         NaN        NaN
 foot_joint->0.3@150          history_mlp-dr   d_return_after  479.304528   33.677239 924.931816   20   20         NaN        NaN
 foot_joint->0.3@150          history_mlp-dr      fell_within    0.000000    0.000000   0.000000   20   20         NaN        NaN
 foot_joint->0.3@150          history_mlp-dr             drop    0.120800   -0.034359   0.275958   20   20         NaN        NaN
 foot_joint->0.3@150          history_mlp-dr        recovered   -0.015000   -0.037903   0.007903   20   20         NaN        NaN
 foot_joint->0.3@150                  rma-dr d_survival_after  148.696944   27.087405 270.306484   20   20         NaN        NaN
 foot_joint->0.3@150                  rma-dr   d_return_after  485.464448   62.884454 908.044442   20   20         NaN        NaN
 foot_joint->0.3@150                  rma-dr      fell_within    0.000000    0.000000   0.000000   20   20         NaN        NaN
 foot_joint->0.3@150                  rma-dr             drop    0.268525    0.094960   0.442090   20   20         NaN        NaN
 foot_joint->0.3@150                  rma-dr        recovered    0.000000    0.000000   0.000000   20   20         NaN        NaN
 foot_joint->0.3@150         rma-history_mlp d_survival_after    9.839444  -59.036304  78.715193   20   20         NaN        NaN
 foot_joint->0.3@150         rma-history_mlp   d_return_after    6.159921 -239.127706 251.447548   20   20         NaN        NaN
 foot_joint->0.3@150         rma-history_mlp      fell_within    0.000000    0.000000   0.000000   20   20         NaN        NaN
 foot_joint->0.3@150         rma-history_mlp             drop    0.147725   -0.013047   0.308496   20   20         NaN        NaN
 foot_joint->0.3@150         rma-history_mlp        recovered    0.015000   -0.007903   0.037903   20   20         NaN        NaN
 foot_joint->0.3@150              oracle-rma d_survival_after  -92.491944 -185.646758   0.662869   20   20         NaN        NaN
 foot_joint->0.3@150              oracle-rma   d_return_after -270.045639 -573.827582  33.736304   20   20         NaN        NaN
 foot_joint->0.3@150              oracle-rma      fell_within    0.000000    0.000000   0.000000   20   20         NaN        NaN
 foot_joint->0.3@150              oracle-rma             drop    0.129376   -0.016897   0.275649   20   20         NaN        NaN
 foot_joint->0.3@150              oracle-rma        recovered    0.000000    0.000000   0.000000   20   20         NaN        NaN
 foot_joint->0.3@150          rma_true_z-rma d_survival_after  -27.491944 -106.086601  51.102712   20   20  -98.734116  43.750227
 foot_joint->0.3@150          rma_true_z-rma   d_return_after  -95.332754 -366.221360 175.555852   20   20 -332.520648 141.855141
 foot_joint->0.3@150          rma_true_z-rma      fell_within    0.000000    0.000000   0.000000   20   20    0.000000   0.000000
 foot_joint->0.3@150          rma_true_z-rma             drop    0.045774   -0.111725   0.203272   20   20   -0.021260   0.112808
 foot_joint->0.3@150          rma_true_z-rma        recovered    0.000000    0.000000   0.000000   20   20    0.000000   0.000000
 foot_joint->0.3@150          hmlp_frozen-dr d_survival_after   89.889643  -41.769077 221.548362   20   20         NaN        NaN
 foot_joint->0.3@150          hmlp_frozen-dr   d_return_after  321.287532 -133.993686 776.568750   20   20         NaN        NaN
 foot_joint->0.3@150          hmlp_frozen-dr      fell_within    0.000000    0.000000   0.000000   20   20         NaN        NaN
 foot_joint->0.3@150          hmlp_frozen-dr             drop   -0.013856   -0.186792   0.159080   20   20         NaN        NaN
 foot_joint->0.3@150          hmlp_frozen-dr        recovered    0.000000    0.000000   0.000000   20   20         NaN        NaN
 foot_joint->0.3@150 hmlp_frozen-history_mlp d_survival_after  -48.967857 -136.055470  38.119756   20   20         NaN        NaN
 foot_joint->0.3@150 hmlp_frozen-history_mlp   d_return_after -158.016995 -461.517472 145.483482   20   20         NaN        NaN
 foot_joint->0.3@150 hmlp_frozen-history_mlp      fell_within    0.000000    0.000000   0.000000   20   20         NaN        NaN
 foot_joint->0.3@150 hmlp_frozen-history_mlp             drop   -0.134656   -0.294735   0.025423   20   20         NaN        NaN
 foot_joint->0.3@150 hmlp_frozen-history_mlp        recovered    0.015000   -0.007903   0.037903   20   20         NaN        NaN
 foot_joint->0.3@150         rma-hmlp_frozen d_survival_after   58.807302  -17.189315 134.803918   20   20         NaN        NaN
 foot_joint->0.3@150         rma-hmlp_frozen   d_return_after  164.176916 -100.738637 429.092469   20   20         NaN        NaN
 foot_joint->0.3@150         rma-hmlp_frozen      fell_within    0.000000    0.000000   0.000000   20   20         NaN        NaN
 foot_joint->0.3@150         rma-hmlp_frozen             drop    0.282381    0.104526   0.460236   20   20         NaN        NaN
 foot_joint->0.3@150         rma-hmlp_frozen        recovered    0.000000    0.000000   0.000000   20   20         NaN        NaN
  leg_joint->0.3@150               oracle-dr d_survival_after  -64.442778 -169.976116  41.090561   20   20         NaN        NaN
  leg_joint->0.3@150               oracle-dr   d_return_after -162.033993 -509.666732 185.598745   20   20         NaN        NaN
  leg_joint->0.3@150               oracle-dr      fell_within    0.030000   -0.193237   0.253237   20   20         NaN        NaN
  leg_joint->0.3@150               oracle-dr             drop    0.318824    0.129005   0.508643   20   20         NaN        NaN
  leg_joint->0.3@150               oracle-dr        recovered    0.000000    0.000000   0.000000   20   20         NaN        NaN
  leg_joint->0.3@150          history_mlp-dr d_survival_after   -5.955139 -101.371496  89.461218   20   20         NaN        NaN
  leg_joint->0.3@150          history_mlp-dr   d_return_after    9.252262 -318.592174 337.096698   20   20         NaN        NaN
  leg_joint->0.3@150          history_mlp-dr      fell_within    0.223333   -0.019825   0.466491   20   20         NaN        NaN
  leg_joint->0.3@150          history_mlp-dr             drop    0.142311   -0.065700   0.350322   20   20         NaN        NaN
  leg_joint->0.3@150          history_mlp-dr        recovered    0.000000    0.000000   0.000000   20   20         NaN        NaN
  leg_joint->0.3@150                  rma-dr d_survival_after  -15.497500 -107.078033  76.083033   20   20         NaN        NaN
  leg_joint->0.3@150                  rma-dr   d_return_after  -30.423576 -335.717480 274.870328   20   20         NaN        NaN
  leg_joint->0.3@150                  rma-dr      fell_within    0.249722    0.011998   0.487447   20   20         NaN        NaN
  leg_joint->0.3@150                  rma-dr             drop    0.164564   -0.033117   0.362245   20   20         NaN        NaN
  leg_joint->0.3@150                  rma-dr        recovered    0.000000    0.000000   0.000000   20   20         NaN        NaN
  leg_joint->0.3@150         rma-history_mlp d_survival_after   -9.542361  -94.292234  75.207512   20   20         NaN        NaN
  leg_joint->0.3@150         rma-history_mlp   d_return_after  -39.675838 -332.472138 253.120461   20   20         NaN        NaN
  leg_joint->0.3@150         rma-history_mlp      fell_within    0.026389   -0.211299   0.264077   20   20         NaN        NaN
  leg_joint->0.3@150         rma-history_mlp             drop    0.022253   -0.141471   0.185976   20   20         NaN        NaN
  leg_joint->0.3@150         rma-history_mlp        recovered    0.000000    0.000000   0.000000   20   20         NaN        NaN
  leg_joint->0.3@150              oracle-rma d_survival_after  -48.945278 -145.233502  47.342946   20   20         NaN        NaN
  leg_joint->0.3@150              oracle-rma   d_return_after -131.610417 -446.993116 183.772282   20   20         NaN        NaN
  leg_joint->0.3@150              oracle-rma      fell_within   -0.219722   -0.436847  -0.002597   20   20         NaN        NaN
  leg_joint->0.3@150              oracle-rma             drop    0.154260    0.016249   0.292271   20   20         NaN        NaN
  leg_joint->0.3@150              oracle-rma        recovered    0.000000    0.000000   0.000000   20   20         NaN        NaN
  leg_joint->0.3@150          rma_true_z-rma d_survival_after   15.984722  -95.815449 127.784894   20   20  -65.024310  96.993754
  leg_joint->0.3@150          rma_true_z-rma   d_return_after   46.880182 -323.633495 417.393859   20   20 -223.203474 316.963838
  leg_joint->0.3@150          rma_true_z-rma      fell_within   -0.049722   -0.311582   0.212137   20   20   -0.190606   0.091161
  leg_joint->0.3@150          rma_true_z-rma             drop    0.068534   -0.073322   0.210389   20   20   -0.007473   0.144540
  leg_joint->0.3@150          rma_true_z-rma        recovered   -0.005000   -0.015465   0.005465   20   20   -0.015465   0.005465
  leg_joint->0.3@150          hmlp_frozen-dr d_survival_after  -31.954921 -135.346023  71.436182   20   20         NaN        NaN
  leg_joint->0.3@150          hmlp_frozen-dr   d_return_after  -87.874891 -437.025765 261.275983   20   20         NaN        NaN
  leg_joint->0.3@150          hmlp_frozen-dr      fell_within    0.065000   -0.193516   0.323516   20   20         NaN        NaN
  leg_joint->0.3@150          hmlp_frozen-dr             drop    0.019351   -0.181174   0.219877   20   20         NaN        NaN
  leg_joint->0.3@150          hmlp_frozen-dr        recovered   -0.016667   -0.051550   0.018217   20   20         NaN        NaN
  leg_joint->0.3@150 hmlp_frozen-history_mlp d_survival_after  -25.999782 -123.599870  71.600307   20   20         NaN        NaN
  leg_joint->0.3@150 hmlp_frozen-history_mlp   d_return_after  -97.127153 -435.800687 241.546380   20   20         NaN        NaN
  leg_joint->0.3@150 hmlp_frozen-history_mlp      fell_within   -0.158333   -0.416816   0.100150   20   20         NaN        NaN
  leg_joint->0.3@150 hmlp_frozen-history_mlp             drop   -0.122960   -0.290268   0.044348   20   20         NaN        NaN
  leg_joint->0.3@150 hmlp_frozen-history_mlp        recovered   -0.016667   -0.051550   0.018217   20   20         NaN        NaN
  leg_joint->0.3@150         rma-hmlp_frozen d_survival_after   16.457421  -77.419334 110.334175   20   20         NaN        NaN
  leg_joint->0.3@150         rma-hmlp_frozen   d_return_after   57.451315 -259.646237 374.548867   20   20         NaN        NaN
  leg_joint->0.3@150         rma-hmlp_frozen      fell_within    0.184722   -0.068740   0.438184   20   20         NaN        NaN
  leg_joint->0.3@150         rma-hmlp_frozen             drop    0.145213   -0.008218   0.298643   20   20         NaN        NaN
  leg_joint->0.3@150         rma-hmlp_frozen        recovered    0.016667   -0.018217   0.051550   20   20         NaN        NaN
thigh_joint->0.3@150               oracle-dr d_survival_after  -37.601667 -150.987591  75.784257   20   20         NaN        NaN
thigh_joint->0.3@150               oracle-dr   d_return_after -123.782379 -484.714830 237.150071   20   20         NaN        NaN
thigh_joint->0.3@150               oracle-dr      fell_within    0.100000   -0.146716   0.346716   20   20         NaN        NaN
thigh_joint->0.3@150               oracle-dr             drop    0.309330    0.122642   0.496019   20   20         NaN        NaN
thigh_joint->0.3@150               oracle-dr        recovered    0.000000    0.000000   0.000000   20   20         NaN        NaN
thigh_joint->0.3@150          history_mlp-dr d_survival_after  -15.905556  -64.673884  32.862772   20   20         NaN        NaN
thigh_joint->0.3@150          history_mlp-dr   d_return_after  -60.160850 -217.977662  97.655962   20   20         NaN        NaN
thigh_joint->0.3@150          history_mlp-dr      fell_within    0.182222   -0.050714   0.415159   20   20         NaN        NaN
thigh_joint->0.3@150          history_mlp-dr             drop    0.160972   -0.028821   0.350765   20   20         NaN        NaN
thigh_joint->0.3@150          history_mlp-dr        recovered   -0.010000   -0.024405   0.004405   20   20         NaN        NaN
thigh_joint->0.3@150                  rma-dr d_survival_after   25.958512  -44.904805  96.821829   20   20         NaN        NaN
thigh_joint->0.3@150                  rma-dr   d_return_after   64.980399 -168.832156 298.792954   20   20         NaN        NaN
thigh_joint->0.3@150                  rma-dr      fell_within    0.152857   -0.089483   0.395197   20   20         NaN        NaN
thigh_joint->0.3@150                  rma-dr             drop    0.186304    0.003122   0.369487   20   20         NaN        NaN
thigh_joint->0.3@150                  rma-dr        recovered    0.000000    0.000000   0.000000   20   20         NaN        NaN
thigh_joint->0.3@150         rma-history_mlp d_survival_after   41.864067  -20.443889 104.172023   20   20         NaN        NaN
thigh_joint->0.3@150         rma-history_mlp   d_return_after  125.141249  -86.874871 337.157369   20   20         NaN        NaN
thigh_joint->0.3@150         rma-history_mlp      fell_within   -0.029365   -0.257589   0.198859   20   20         NaN        NaN
thigh_joint->0.3@150         rma-history_mlp             drop    0.025332   -0.129744   0.180408   20   20         NaN        NaN
thigh_joint->0.3@150         rma-history_mlp        recovered    0.010000   -0.004405   0.024405   20   20         NaN        NaN
thigh_joint->0.3@150              oracle-rma d_survival_after  -63.560179 -182.380935  55.260578   20   20         NaN        NaN
thigh_joint->0.3@150              oracle-rma   d_return_after -188.762779 -572.465915 194.940358   20   20         NaN        NaN
thigh_joint->0.3@150              oracle-rma      fell_within   -0.052857   -0.295197   0.189483   20   20         NaN        NaN
thigh_joint->0.3@150              oracle-rma             drop    0.123026   -0.028021   0.274073   20   20         NaN        NaN
thigh_joint->0.3@150              oracle-rma        recovered    0.000000    0.000000   0.000000   20   20         NaN        NaN
thigh_joint->0.3@150          rma_true_z-rma d_survival_after  -58.225179 -157.969698  41.519341   20   20 -122.563546   6.113189
thigh_joint->0.3@150          rma_true_z-rma   d_return_after -182.724453 -511.421839 145.972933   20   20 -398.773342  33.324436
thigh_joint->0.3@150          rma_true_z-rma      fell_within   -0.082857   -0.332228   0.166514   20   20   -0.255899   0.090185
thigh_joint->0.3@150          rma_true_z-rma             drop    0.048287   -0.093154   0.189728   20   20   -0.037707   0.134281
thigh_joint->0.3@150          rma_true_z-rma        recovered    0.000000    0.000000   0.000000   20   20    0.000000   0.000000
thigh_joint->0.3@150          hmlp_frozen-dr d_survival_after  -17.994563  -83.390656  47.401529   20   20         NaN        NaN
thigh_joint->0.3@150          hmlp_frozen-dr   d_return_after  -59.530446 -276.214556 157.153663   20   20         NaN        NaN
thigh_joint->0.3@150          hmlp_frozen-dr      fell_within   -0.025000   -0.263922   0.213922   20   20         NaN        NaN
thigh_joint->0.3@150          hmlp_frozen-dr             drop    0.047447   -0.137492   0.232386   20   20         NaN        NaN
thigh_joint->0.3@150          hmlp_frozen-dr        recovered   -0.012500   -0.038663   0.013663   20   20         NaN        NaN
thigh_joint->0.3@150 hmlp_frozen-history_mlp d_survival_after   -2.089008  -57.878427  53.700411   20   20         NaN        NaN
thigh_joint->0.3@150 hmlp_frozen-history_mlp   d_return_after    0.630403 -191.837504 193.098311   20   20         NaN        NaN
thigh_joint->0.3@150 hmlp_frozen-history_mlp      fell_within   -0.207222   -0.431754   0.017310   20   20         NaN        NaN
thigh_joint->0.3@150 hmlp_frozen-history_mlp             drop   -0.113525   -0.270759   0.043710   20   20         NaN        NaN
thigh_joint->0.3@150 hmlp_frozen-history_mlp        recovered   -0.002500   -0.031661   0.026661   20   20         NaN        NaN
thigh_joint->0.3@150         rma-hmlp_frozen d_survival_after   43.953075  -31.520184 119.426335   20   20         NaN        NaN
thigh_joint->0.3@150         rma-hmlp_frozen   d_return_after  124.510846 -132.037973 381.059664   20   20         NaN        NaN
thigh_joint->0.3@150         rma-hmlp_frozen      fell_within    0.177857   -0.056504   0.412219   20   20         NaN        NaN
thigh_joint->0.3@150         rma-hmlp_frozen             drop    0.138857   -0.009898   0.287612   20   20         NaN        NaN
thigh_joint->0.3@150         rma-hmlp_frozen        recovered    0.012500   -0.013663   0.038663   20   20         NaN        NaN

### RMA: z_hat error before / after the change (T0 = 150; mean over seeds of per-step means)

Physical columns are squared errors of e_hat decoded by the linear probe on mu (normalized units; see eval/zdiag.py).

           condition                window  n_steps    z_mse  gain_thigh_joint_sq  gain_leg_joint_sq  gain_foot_joint_sq  mass_sq  friction_sq
 foot_joint->0.3@150     before [T0-50,T0)       50 0.212340             0.044094           0.063623            0.036006 0.194000     0.025450
 foot_joint->0.3@150      after [T0,T0+50)       50 1.923773             0.084037           0.107286            1.058264 0.326793     0.071178
 foot_joint->0.3@150  after [T0+50,T0+150)       69 1.014023             0.063092           0.200812            0.289342 0.388540     0.198341
 foot_joint->0.3@150 after [T0+150,T0+300)        0      NaN                  NaN                NaN                 NaN      NaN          NaN
  leg_joint->0.3@150     before [T0-50,T0)       50 0.213157             0.044290           0.067013            0.035677 0.204386     0.025595
  leg_joint->0.3@150      after [T0,T0+50)       50 0.724039             0.093743           0.809522            0.048958 0.240836     0.034382
  leg_joint->0.3@150  after [T0+50,T0+150)      100 0.445115             0.125433           0.165273            0.082742 0.280254     0.061254
  leg_joint->0.3@150 after [T0+150,T0+300)      150 0.387708             0.133748           0.158209            0.065039 0.258571     0.080078
thigh_joint->0.3@150     before [T0-50,T0)       50 0.213107             0.045756           0.063751            0.033675 0.202902     0.025247
thigh_joint->0.3@150      after [T0,T0+50)       50 0.564504             0.856638           0.088815            0.028926 0.160851     0.031597
thigh_joint->0.3@150  after [T0+50,T0+150)      100 0.233182             0.099338           0.117396            0.034589 0.180329     0.051877
thigh_joint->0.3@150 after [T0+150,T0+300)      150 0.240163             0.085588           0.119818            0.039540 0.181878     0.039390

## (b) Mid-episode change: T0 = 300, gain -> 0.3 (10 episodes per condition per seed)

Only episodes that were still alive at T0 count (`reached_frac`, `n_eps_reached`: fraction / total number over seeds). Each change episode is paired with a no-change CONTROL episode (same seed, identical up to T0 -- checked): `d_survival_after` / `d_return_after` = steps survived / return collected after T0, change minus control (negative = the change hurt). `fell_within`: fell within 200 steps after T0 with the change; `control_fell_within`: the same without the change.

Reward-rate metrics as originally specified (`drop` = mean reward over [T0-50, T0) minus over [T0, T0+100); `recovered` / `recovery_time_median` = a 25-step rolling mean after T0 reaching 90% of the pre-change rate) are reported too, but on Hopper they are close to uninformative: the per-step reward often does not decrease after the change (the robot falls rather than slows down), so nearly every episode 'recovers' in the minimum 25 steps.

           condition      method  reached_frac  d_survival_after  d_return_after  fell_within  control_fell_within      drop  fall_after  recovered  recovery_time_median  n_eps_reached
 foot_joint->0.3@300          dr         0.835       -244.511111     -913.733115     1.000000             0.427778 -0.357837    1.000000   0.933333             25.117647            167
 foot_joint->0.3@300 history_mlp         0.685        -94.633918     -376.404893     1.000000             0.762427 -0.320146    1.000000   0.787573             25.000000            137
 foot_joint->0.3@300 hmlp_frozen         0.800       -147.320437     -569.437755     1.000000             0.595437 -0.344830    1.000000   0.931944             26.088235            160
 foot_joint->0.3@300     nominal         1.000       -580.245000    -2197.583762     1.000000             0.040000 -0.334859    1.000000   1.000000             25.000000            200
 foot_joint->0.3@300      oracle         0.940       -165.991228     -603.044559     1.000000             0.677193 -0.395214    1.000000   0.943275             25.000000            188
 foot_joint->0.3@300         rma         0.835        -83.588552     -344.834402     1.000000             0.829048 -0.377809    1.000000   0.806369             25.000000            167
 foot_joint->0.3@300  rma_true_z         0.950        -97.043333     -388.736213     1.000000             0.849444 -0.347365    1.000000   0.814444             25.000000            190
  leg_joint->0.3@300          dr         0.840        -64.941975     -254.417706     0.624691             0.446914 -0.354946    0.853704   0.935185             26.088235            168
  leg_joint->0.3@300 history_mlp         0.670        -12.202840      -51.297756     0.806328             0.761048 -0.384743    0.994152   0.852005             25.000000            134
  leg_joint->0.3@300 hmlp_frozen         0.795          1.941457       -7.189487     0.539216             0.494118 -0.367796    0.905882   0.962745             26.088235            159
  leg_joint->0.3@300     nominal         1.000       -503.005000    -1910.388789     0.860000             0.040000  0.037801    0.940000   0.650000             25.000000            200
  leg_joint->0.3@300      oracle         0.940        -54.784211     -174.618091     0.710526             0.647368 -0.517630    0.978947   0.964474             25.000000            188
  leg_joint->0.3@300         rma         0.845        -16.409107      -69.070538     0.817798             0.750714 -0.415547    0.968750   0.768036             25.000000            169
  leg_joint->0.3@300  rma_true_z         0.965         -7.150000      -39.479164     0.855000             0.860000 -0.481827    0.955000   0.825000             25.000000            193
thigh_joint->0.3@300          dr         0.805         -9.073203      -35.197825     0.432026             0.432026 -0.405945    0.764052   1.000000             25.000000            161
thigh_joint->0.3@300 history_mlp         0.755         -3.082310      -13.255642     0.760088             0.762135 -0.369526    0.994737   0.838450             25.000000            151
thigh_joint->0.3@300 hmlp_frozen         0.780        -22.713632      -71.152139     0.558824             0.514753 -0.394459    0.976471   1.000000             26.323529            156
thigh_joint->0.3@300     nominal         1.000       -301.115000    -1147.892042     0.475000             0.035000 -0.188371    0.650000   0.795000             25.000000            200
thigh_joint->0.3@300      oracle         0.940        -28.781579      -85.431510     0.715789             0.694737 -0.560103    0.894737   0.950000             25.000000            188
thigh_joint->0.3@300         rma         0.850        -12.015417      -52.583835     0.821250             0.816667 -0.461316    0.966667   0.800000             25.000000            170
thigh_joint->0.3@300  rma_true_z         0.955        -32.919444     -111.963598     0.923889             0.859444 -0.551792    0.990000   0.865000             25.000000            191

Pairwise, Welch over seeds:

           condition                    pair           metric        diff    welch_lo   welch_hi  n_a  n_b   paired_lo  paired_hi
 foot_joint->0.3@300               oracle-dr d_survival_after   78.519883  -53.383542 210.423308   19   18         NaN        NaN
 foot_joint->0.3@300               oracle-dr   d_return_after  310.688555 -146.701461 768.078572   19   18         NaN        NaN
 foot_joint->0.3@300               oracle-dr      fell_within    0.000000    0.000000   0.000000   19   18         NaN        NaN
 foot_joint->0.3@300               oracle-dr             drop   -0.037377   -0.284359   0.209605   19   18         NaN        NaN
 foot_joint->0.3@300               oracle-dr        recovered    0.009942   -0.120213   0.140096   19   18         NaN        NaN
 foot_joint->0.3@300          history_mlp-dr d_survival_after  149.877193   32.973844 266.780542   19   18         NaN        NaN
 foot_joint->0.3@300          history_mlp-dr   d_return_after  537.328221  120.143679 954.512763   19   18         NaN        NaN
 foot_joint->0.3@300          history_mlp-dr      fell_within    0.000000    0.000000   0.000000   19   18         NaN        NaN
 foot_joint->0.3@300          history_mlp-dr             drop    0.037692   -0.211768   0.287152   19   18         NaN        NaN
 foot_joint->0.3@300          history_mlp-dr        recovered   -0.145760   -0.327869   0.036348   19   18         NaN        NaN
 foot_joint->0.3@300                  rma-dr d_survival_after  160.922560   45.924294 275.920825   20   18         NaN        NaN
 foot_joint->0.3@300                  rma-dr   d_return_after  568.898713  157.874914 979.922511   20   18         NaN        NaN
 foot_joint->0.3@300                  rma-dr      fell_within    0.000000    0.000000   0.000000   20   18         NaN        NaN
 foot_joint->0.3@300                  rma-dr             drop   -0.019972   -0.257530   0.217586   20   18         NaN        NaN
 foot_joint->0.3@300                  rma-dr        recovered   -0.126964   -0.309634   0.055705   20   18         NaN        NaN
 foot_joint->0.3@300         rma-history_mlp d_survival_after   11.045367  -44.208032  66.298765   20   19         NaN        NaN
 foot_joint->0.3@300         rma-history_mlp   d_return_after   31.570492 -173.722913 236.863896   20   19         NaN        NaN
 foot_joint->0.3@300         rma-history_mlp      fell_within    0.000000    0.000000   0.000000   20   19         NaN        NaN
 foot_joint->0.3@300         rma-history_mlp             drop   -0.057664   -0.187898   0.072571   20   19         NaN        NaN
 foot_joint->0.3@300         rma-history_mlp        recovered    0.018796   -0.182279   0.219871   20   19         NaN        NaN
 foot_joint->0.3@300              oracle-rma d_survival_after  -82.402676 -168.391920   3.586567   19   20         NaN        NaN
 foot_joint->0.3@300              oracle-rma   d_return_after -258.210158 -546.591553  30.171238   19   20         NaN        NaN
 foot_joint->0.3@300              oracle-rma      fell_within    0.000000    0.000000   0.000000   19   20         NaN        NaN
 foot_joint->0.3@300              oracle-rma             drop   -0.017405   -0.141866   0.107056   19   20         NaN        NaN
 foot_joint->0.3@300              oracle-rma        recovered    0.136906   -0.020202   0.294013   19   20         NaN        NaN
 foot_joint->0.3@300          rma_true_z-rma d_survival_after  -13.454782  -85.915058  59.005495   20   20  -82.563213  55.653650
 foot_joint->0.3@300          rma_true_z-rma   d_return_after  -43.901811 -302.344329 214.540707   20   20 -282.288515 194.484893
 foot_joint->0.3@300          rma_true_z-rma      fell_within    0.000000    0.000000   0.000000   20   20    0.000000   0.000000
 foot_joint->0.3@300          rma_true_z-rma             drop    0.030444   -0.130764   0.191653   20   20   -0.108347   0.169235
 foot_joint->0.3@300          rma_true_z-rma        recovered    0.008075   -0.204008   0.220159   20   20   -0.159629   0.175779
 foot_joint->0.3@300          hmlp_frozen-dr d_survival_after   97.190675  -23.484515 217.865864   18   18         NaN        NaN
 foot_joint->0.3@300          hmlp_frozen-dr   d_return_after  344.295359  -83.622413 772.213132   18   18         NaN        NaN
 foot_joint->0.3@300          hmlp_frozen-dr      fell_within    0.000000    0.000000   0.000000   18   18         NaN        NaN
 foot_joint->0.3@300          hmlp_frozen-dr             drop    0.013008   -0.245881   0.271896   18   18         NaN        NaN
 foot_joint->0.3@300          hmlp_frozen-dr        recovered   -0.001389   -0.161622   0.158844   18   18         NaN        NaN
 foot_joint->0.3@300 hmlp_frozen-history_mlp d_survival_after  -52.686518 -120.807319  15.434282   18   19         NaN        NaN
 foot_joint->0.3@300 hmlp_frozen-history_mlp   d_return_after -193.032862 -435.756195  49.690471   18   19         NaN        NaN
 foot_joint->0.3@300 hmlp_frozen-history_mlp      fell_within    0.000000    0.000000   0.000000   18   19         NaN        NaN
 foot_joint->0.3@300 hmlp_frozen-history_mlp             drop   -0.024684   -0.195131   0.145763   18   19         NaN        NaN
 foot_joint->0.3@300 hmlp_frozen-history_mlp        recovered    0.144371   -0.037101   0.325843   18   19         NaN        NaN
 foot_joint->0.3@300         rma-hmlp_frozen d_survival_after   63.731885   -0.588797 128.052567   20   18         NaN        NaN
 foot_joint->0.3@300         rma-hmlp_frozen   d_return_after  224.603353   -5.766143 454.972849   20   18         NaN        NaN
 foot_joint->0.3@300         rma-hmlp_frozen      fell_within    0.000000    0.000000   0.000000   20   18         NaN        NaN
 foot_joint->0.3@300         rma-hmlp_frozen             drop   -0.032979   -0.183526   0.117567   20   18         NaN        NaN
 foot_joint->0.3@300         rma-hmlp_frozen        recovered   -0.125575   -0.307609   0.056458   20   18         NaN        NaN
  leg_joint->0.3@300               oracle-dr d_survival_after   10.157765 -102.606644 122.922173   19   18         NaN        NaN
  leg_joint->0.3@300               oracle-dr   d_return_after   79.799615 -307.127145 466.726375   19   18         NaN        NaN
  leg_joint->0.3@300               oracle-dr      fell_within    0.085835   -0.148906   0.320576   19   18         NaN        NaN
  leg_joint->0.3@300               oracle-dr             drop   -0.162683   -0.366221   0.040854   19   18         NaN        NaN
  leg_joint->0.3@300               oracle-dr        recovered    0.029288   -0.095051   0.153628   19   18         NaN        NaN
  leg_joint->0.3@300          history_mlp-dr d_survival_after   52.739135  -42.926699 148.404969   19   18         NaN        NaN
  leg_joint->0.3@300          history_mlp-dr   d_return_after  203.119950 -133.522681 539.762581   19   18         NaN        NaN
  leg_joint->0.3@300          history_mlp-dr      fell_within    0.181637   -0.026235   0.389509   19   18         NaN        NaN
  leg_joint->0.3@300          history_mlp-dr             drop   -0.029797   -0.235608   0.176014   19   18         NaN        NaN
  leg_joint->0.3@300          history_mlp-dr        recovered   -0.083180   -0.229212   0.062852   19   18         NaN        NaN
  leg_joint->0.3@300                  rma-dr d_survival_after   48.532868  -46.908261 143.973998   20   18         NaN        NaN
  leg_joint->0.3@300                  rma-dr   d_return_after  185.347168 -150.354938 521.049273   20   18         NaN        NaN
  leg_joint->0.3@300                  rma-dr      fell_within    0.193106   -0.022114   0.408326   20   18         NaN        NaN
  leg_joint->0.3@300                  rma-dr             drop   -0.060601   -0.247837   0.126635   20   18         NaN        NaN
  leg_joint->0.3@300                  rma-dr        recovered   -0.167149   -0.340318   0.006019   20   18         NaN        NaN
  leg_joint->0.3@300         rma-history_mlp d_survival_after   -4.206267  -41.280892  32.868359   20   19         NaN        NaN
  leg_joint->0.3@300         rma-history_mlp   d_return_after  -17.772782 -138.101719 102.556155   20   19         NaN        NaN
  leg_joint->0.3@300         rma-history_mlp      fell_within    0.011469   -0.137592   0.160530   20   19         NaN        NaN
  leg_joint->0.3@300         rma-history_mlp             drop   -0.030804   -0.197419   0.135811   20   19         NaN        NaN
  leg_joint->0.3@300         rma-history_mlp        recovered   -0.083969   -0.244270   0.076331   20   19         NaN        NaN
  leg_joint->0.3@300              oracle-rma d_survival_after  -38.375103 -112.900463  36.150256   19   20         NaN        NaN
  leg_joint->0.3@300              oracle-rma   d_return_after -105.547553 -346.074172 134.979067   19   20         NaN        NaN
  leg_joint->0.3@300              oracle-rma      fell_within   -0.107271   -0.294588   0.080045   19   20         NaN        NaN
  leg_joint->0.3@300              oracle-rma             drop   -0.102082   -0.265697   0.061532   19   20         NaN        NaN
  leg_joint->0.3@300              oracle-rma        recovered    0.196438    0.055312   0.337564   19   20         NaN        NaN
  leg_joint->0.3@300          rma_true_z-rma d_survival_after    9.259107  -32.776575  51.294789   20   20  -31.214800  49.733014
  leg_joint->0.3@300          rma_true_z-rma   d_return_after   29.591374 -118.010873 177.193622   20   20 -111.893151 171.075900
  leg_joint->0.3@300          rma_true_z-rma      fell_within    0.037202   -0.121536   0.195941   20   20   -0.117315   0.191720
  leg_joint->0.3@300          rma_true_z-rma             drop   -0.066280   -0.259686   0.127127   20   20   -0.203296   0.070737
  leg_joint->0.3@300          rma_true_z-rma        recovered    0.056964   -0.142485   0.256414   20   20   -0.097640   0.211569
  leg_joint->0.3@300          hmlp_frozen-dr d_survival_after   66.883432  -45.058124 178.824988   17   18         NaN        NaN
  leg_joint->0.3@300          hmlp_frozen-dr   d_return_after  247.228219 -138.831666 633.288103   17   18         NaN        NaN
  leg_joint->0.3@300          hmlp_frozen-dr      fell_within   -0.085476   -0.354591   0.183640   17   18         NaN        NaN
  leg_joint->0.3@300          hmlp_frozen-dr             drop   -0.012850   -0.231210   0.205510   17   18         NaN        NaN
  leg_joint->0.3@300          hmlp_frozen-dr        recovered    0.027560   -0.097058   0.152177   17   18         NaN        NaN
  leg_joint->0.3@300 hmlp_frozen-history_mlp d_survival_after   14.144297  -59.556255  87.844849   17   19         NaN        NaN
  leg_joint->0.3@300 hmlp_frozen-history_mlp   d_return_after   44.108269 -197.165822 285.382359   17   19         NaN        NaN
  leg_joint->0.3@300 hmlp_frozen-history_mlp      fell_within   -0.267113   -0.491720  -0.042505   17   19         NaN        NaN
  leg_joint->0.3@300 hmlp_frozen-history_mlp             drop    0.016947   -0.185010   0.218904   17   19         NaN        NaN
  leg_joint->0.3@300 hmlp_frozen-history_mlp        recovered    0.110740    0.007028   0.214452   17   19         NaN        NaN
  leg_joint->0.3@300         rma-hmlp_frozen d_survival_after  -18.350564  -91.748643  55.047516   20   17         NaN        NaN
  leg_joint->0.3@300         rma-hmlp_frozen   d_return_after  -61.881051 -301.783781 178.021679   20   17         NaN        NaN
  leg_joint->0.3@300         rma-hmlp_frozen      fell_within    0.278582    0.047321   0.509843   20   17         NaN        NaN
  leg_joint->0.3@300         rma-hmlp_frozen             drop   -0.047751   -0.230696   0.135194   20   17         NaN        NaN
  leg_joint->0.3@300         rma-hmlp_frozen        recovered   -0.194709   -0.336075  -0.053343   20   17         NaN        NaN
thigh_joint->0.3@300               oracle-dr d_survival_after  -19.708376  -74.621384  35.204631   19   17         NaN        NaN
thigh_joint->0.3@300               oracle-dr   d_return_after  -50.233685 -223.589149 123.121779   19   17         NaN        NaN
thigh_joint->0.3@300               oracle-dr      fell_within    0.283763    0.010630   0.556897   19   17         NaN        NaN
thigh_joint->0.3@300               oracle-dr             drop   -0.154158   -0.372756   0.064440   19   17         NaN        NaN
thigh_joint->0.3@300               oracle-dr        recovered   -0.050000   -0.103888   0.003888   19   17         NaN        NaN
thigh_joint->0.3@300          history_mlp-dr d_survival_after    5.990893  -23.703830  35.685616   19   17         NaN        NaN
thigh_joint->0.3@300          history_mlp-dr   d_return_after   21.942183  -82.870492 126.754858   19   17         NaN        NaN
thigh_joint->0.3@300          history_mlp-dr      fell_within    0.328062    0.081171   0.574952   19   17         NaN        NaN
thigh_joint->0.3@300          history_mlp-dr             drop    0.036419   -0.160176   0.233013   19   17         NaN        NaN
thigh_joint->0.3@300          history_mlp-dr        recovered   -0.161550   -0.245705  -0.077395   19   17         NaN        NaN
thigh_joint->0.3@300                  rma-dr d_survival_after   -2.942214  -34.792433  28.908005   20   17         NaN        NaN
thigh_joint->0.3@300                  rma-dr   d_return_after  -17.386010 -132.799273  98.027253   20   17         NaN        NaN
thigh_joint->0.3@300                  rma-dr      fell_within    0.389224    0.140846   0.637602   20   17         NaN        NaN
thigh_joint->0.3@300                  rma-dr             drop   -0.055371   -0.242261   0.131520   20   17         NaN        NaN
thigh_joint->0.3@300                  rma-dr        recovered   -0.200000   -0.341631  -0.058369   20   17         NaN        NaN
thigh_joint->0.3@300         rma-history_mlp d_survival_after   -8.933107  -30.970720  13.104507   20   19         NaN        NaN
thigh_joint->0.3@300         rma-history_mlp   d_return_after  -39.328193 -121.018393  42.362006   20   19         NaN        NaN
thigh_joint->0.3@300         rma-history_mlp      fell_within    0.061162   -0.098902   0.221226   20   19         NaN        NaN
thigh_joint->0.3@300         rma-history_mlp             drop   -0.091790   -0.235696   0.052117   20   19         NaN        NaN
thigh_joint->0.3@300         rma-history_mlp        recovered   -0.038450   -0.198897   0.121996   20   19         NaN        NaN
thigh_joint->0.3@300              oracle-rma d_survival_after  -16.766162  -68.649017  35.116692   19   20         NaN        NaN
thigh_joint->0.3@300              oracle-rma   d_return_after  -32.847675 -195.429169 129.733820   19   20         NaN        NaN
thigh_joint->0.3@300              oracle-rma      fell_within   -0.105461   -0.307484   0.096563   19   20         NaN        NaN
thigh_joint->0.3@300              oracle-rma             drop   -0.098787   -0.273694   0.076119   19   20         NaN        NaN
thigh_joint->0.3@300              oracle-rma        recovered    0.150000    0.000748   0.299252   19   20         NaN        NaN
thigh_joint->0.3@300          rma_true_z-rma d_survival_after  -20.904028  -82.553005  40.744949   20   20  -80.977074  39.169018
thigh_joint->0.3@300          rma_true_z-rma   d_return_after  -59.379763 -262.118419 143.358894   20   20 -256.428456 137.668931
thigh_joint->0.3@300          rma_true_z-rma      fell_within    0.102639   -0.036162   0.241440   20   20   -0.029536   0.234814
thigh_joint->0.3@300          rma_true_z-rma             drop   -0.090476   -0.227446   0.046493   20   20   -0.202806   0.021853
thigh_joint->0.3@300          rma_true_z-rma        recovered    0.065000   -0.134387   0.264387   20   20   -0.085529   0.215529
thigh_joint->0.3@300          hmlp_frozen-dr d_survival_after  -13.640430  -69.500110  42.219251   17   17         NaN        NaN
thigh_joint->0.3@300          hmlp_frozen-dr   d_return_after  -35.954314 -227.619871 155.711242   17   17         NaN        NaN
thigh_joint->0.3@300          hmlp_frozen-dr      fell_within    0.126797   -0.170881   0.424476   17   17         NaN        NaN
thigh_joint->0.3@300          hmlp_frozen-dr             drop    0.011486   -0.211558   0.234530   17   17         NaN        NaN
thigh_joint->0.3@300          hmlp_frozen-dr        recovered    0.000000    0.000000   0.000000   17   17         NaN        NaN
thigh_joint->0.3@300 hmlp_frozen-history_mlp d_survival_after  -19.631322  -71.440454  32.177810   17   19         NaN        NaN
thigh_joint->0.3@300 hmlp_frozen-history_mlp   d_return_after  -57.896497 -234.413899 118.620904   17   19         NaN        NaN
thigh_joint->0.3@300 hmlp_frozen-history_mlp      fell_within   -0.201264   -0.436641   0.034113   17   19         NaN        NaN
thigh_joint->0.3@300 hmlp_frozen-history_mlp             drop   -0.024932   -0.216082   0.166217   17   19         NaN        NaN
thigh_joint->0.3@300 hmlp_frozen-history_mlp        recovered    0.161550    0.077395   0.245705   17   19         NaN        NaN
thigh_joint->0.3@300         rma-hmlp_frozen d_survival_after   10.698215  -42.246953  63.643384   20   17         NaN        NaN
thigh_joint->0.3@300         rma-hmlp_frozen   d_return_after   18.568304 -163.805781 200.942390   20   17         NaN        NaN
thigh_joint->0.3@300         rma-hmlp_frozen      fell_within    0.262426    0.025475   0.499378   20   17         NaN        NaN
thigh_joint->0.3@300         rma-hmlp_frozen             drop   -0.066857   -0.247924   0.114210   20   17         NaN        NaN
thigh_joint->0.3@300         rma-hmlp_frozen        recovered   -0.200000   -0.341631  -0.058369   20   17         NaN        NaN

### RMA: z_hat error before / after the change (T0 = 300; mean over seeds of per-step means)

Physical columns are squared errors of e_hat decoded by the linear probe on mu (normalized units; see eval/zdiag.py).

           condition                window  n_steps    z_mse  gain_thigh_joint_sq  gain_leg_joint_sq  gain_foot_joint_sq  mass_sq  friction_sq
 foot_joint->0.3@300     before [T0-50,T0)       50 0.209779             0.040488           0.054982            0.038631 0.191060     0.043491
 foot_joint->0.3@300      after [T0,T0+50)       50 2.310790             0.058501           0.087961            1.511385 0.207455     0.069374
 foot_joint->0.3@300  after [T0+50,T0+150)       48 0.867828             0.107434           0.373371            0.328618 0.186284     0.129540
 foot_joint->0.3@300 after [T0+150,T0+300)        0      NaN                  NaN                NaN                 NaN      NaN          NaN
  leg_joint->0.3@300     before [T0-50,T0)       50 0.211213             0.037365           0.059219            0.042185 0.202270     0.040887
  leg_joint->0.3@300      after [T0,T0+50)       50 0.909741             0.082523           1.106465            0.059440 0.262046     0.051075
  leg_joint->0.3@300  after [T0+50,T0+150)      100 0.395631             0.136131           0.165562            0.081754 0.235782     0.094355
  leg_joint->0.3@300 after [T0+150,T0+300)      150 0.371651             0.148817           0.141299            0.066145 0.299646     0.087736
thigh_joint->0.3@300     before [T0-50,T0)       50 0.203647             0.045704           0.062027            0.036837 0.182102     0.037639
thigh_joint->0.3@300      after [T0,T0+50)       50 0.654877             0.864414           0.105216            0.035299 0.175378     0.045370
thigh_joint->0.3@300  after [T0+50,T0+150)      100 0.249758             0.092793           0.124017            0.039445 0.197361     0.075221
thigh_joint->0.3@300 after [T0+150,T0+300)      150 0.228105             0.101003           0.157310            0.033597 0.207029     0.044302

