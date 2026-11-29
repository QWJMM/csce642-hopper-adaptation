# Main results (Hopper-v5, gains [0.3, 1.3], mass [0.7, 1.3], friction [0.5, 1.5], 2M steps, target_kl = 0.02)

Deterministic evaluation on the 50 training-range parameter sets (2 episodes each) and on the nominal parameters (10 episodes). Each seed's value is the mean over parameter sets; cells show the mean over seeds with a t-distribution 95% interval over seeds.

| Method | Seeds | Return (train range) | Episode length | Fall rate | Return per step | Return (nominal params) | IQM return (rliable CI*) |
|---|---|---|---|---|---|---|---|
| Nominal | 20 | 554.1 [478.4, 629.7] | 184.8 [164.0, 205.5] | 0.965 [0.948, 0.982] | 2.650 [2.530, 2.770] | 3389.7 [3225.9, 3553.5] | 362.7 [356.3, 369.7] |
| DR | 20 | 982.5 [814.1, 1150.8] | 343.2 [284.1, 402.3] | 0.923 [0.871, 0.975] | 2.755 [2.716, 2.793] | 1892.0 [1481.5, 2302.5] | 746.0 [720.2, 773.2] |
| Oracle | 20 | 1077.5 [1002.6, 1152.4] | 378.1 [352.9, 403.4] | 0.875 [0.843, 0.907] | 2.858 [2.814, 2.901] | 1623.6 [1340.5, 1906.7] | 845.4 [819.7, 873.4] |
| History-MLP (learned encoder) | 20 | 734.8 [697.7, 772.0] | 252.3 [239.4, 265.1] | 0.993 [0.989, 0.998] | 2.800 [2.766, 2.834] | 1308.1 [1121.2, 1495.0] | 632.0 [612.8, 650.8] |
| History-MLP (frozen encoder) | 20 | 832.9 [732.3, 933.5] | 297.0 [259.4, 334.6] | 0.968 [0.943, 0.992] | 2.717 [2.660, 2.775] | 1501.8 [1227.6, 1775.9] | 672.6 [651.1, 695.1] |
| RMA | 20 | 1047.6 [981.5, 1113.7] | 360.5 [337.7, 383.2] | 0.913 [0.889, 0.938] | 2.902 [2.880, 2.924] | 1411.6 [1260.4, 1562.8] | 882.9 [859.3, 908.1] |
| RMA (true z) | 20 | 1120.0 [1039.2, 1200.7] | 384.2 [357.9, 410.5] | 0.891 [0.861, 0.922] | 2.922 [2.896, 2.949] | 1491.4 [1246.0, 1736.9] | 924.5 [896.8, 952.5] |
| RMA (nominal z) | 20 | 680.4 [624.4, 736.3] | 222.9 [206.7, 239.2] | 0.969 [0.953, 0.985] | 2.853 [2.822, 2.884] | 1491.4 [1246.0, 1736.9] | 472.6 [462.5, 482.7] |

\* IQM over all (seed, parameter set) cells with rliable's stratified-bootstrap interval, which resamples seeds within each parameter set and keeps the parameter sets fixed; it is therefore narrower than the seed-level t intervals and should not be used alone for conclusions.
RMA (true z) / RMA (nominal z) are evaluations of the same trained RMA models with z = mu(e) or z = mu(e_nominal) instead of z_hat (no extra training).
