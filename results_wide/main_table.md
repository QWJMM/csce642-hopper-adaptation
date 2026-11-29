# Main results (Hopper-v5, gains [0.1, 1.5], mass [0.5, 1.5], friction [0.5, 1.5], 2M steps, target_kl = 0.02)

Deterministic evaluation on the 50 training-range parameter sets (2 episodes each) and on the nominal parameters (10 episodes). Each seed's value is the mean over parameter sets; cells show the mean over seeds with a t-distribution 95% interval over seeds.

| Method | Seeds | Return (train range) | Episode length | Fall rate | Return per step | Return (nominal params) | IQM return (rliable CI*) |
|---|---|---|---|---|---|---|---|
| Nominal | 10 | 471.6 [365.6, 577.6] | 159.5 [130.4, 188.6] | 0.980 [0.965, 0.995] | 2.551 [2.352, 2.750] | 3285.8 [2976.6, 3594.9] | 334.1 [323.6, 343.4] |
| DR | 10 | 653.0 [538.4, 767.5] | 233.5 [195.3, 271.7] | 0.984 [0.966, 1.002] | 2.627 [2.530, 2.725] | 1531.1 [1004.6, 2057.6] | 493.0 [475.2, 512.8] |
| Oracle | 10 | 787.4 [722.2, 852.7] | 271.6 [248.6, 294.5] | 0.965 [0.940, 0.990] | 2.820 [2.792, 2.848] | 1527.8 [938.9, 2116.8] | 633.9 [616.5, 651.7] |
| History-MLP (learned encoder) | 10 | 589.1 [553.0, 625.2] | 203.8 [191.8, 215.7] | 0.997 [0.994, 1.000] | 2.742 [2.680, 2.803] | 1172.7 [1081.5, 1263.8] | 480.7 [468.3, 494.0] |
| History-MLP (frozen encoder) | 10 | 718.6 [603.0, 834.2] | 249.4 [214.6, 284.3] | 0.984 [0.962, 1.006] | 2.690 [2.630, 2.751] | 1317.2 [965.4, 1669.1] | 535.5 [518.0, 554.9] |
| RMA | 10 | 734.5 [672.9, 796.1] | 253.3 [233.5, 273.2] | 0.974 [0.958, 0.990] | 2.804 [2.758, 2.850] | 1134.2 [791.6, 1476.9] | 605.6 [585.6, 624.5] |
| RMA (true z) | 10 | 838.5 [729.7, 947.3] | 284.9 [252.6, 317.2] | 0.956 [0.932, 0.980] | 2.861 [2.800, 2.922] | 1520.5 [891.8, 2149.1] | 677.3 [655.7, 701.9] |
| RMA (nominal z) | 10 | 615.6 [550.2, 680.9] | 206.0 [188.0, 224.1] | 0.978 [0.958, 0.998] | 2.776 [2.719, 2.832] | 1520.5 [891.8, 2149.1] | 419.5 [408.5, 431.7] |

\* IQM over all (seed, parameter set) cells with rliable's stratified-bootstrap interval, which resamples seeds within each parameter set and keeps the parameter sets fixed; it is therefore narrower than the seed-level t intervals and should not be used alone for conclusions.
RMA (true z) / RMA (nominal z) are evaluations of the same trained RMA models with z = mu(e) or z = mu(e_nominal) instead of z_hat (no extra training).
