# Pairwise comparisons (seed level)

Difference of seed-level means (training-range evaluation). `welch_*`: Welch t 95% interval over independent seeds. `paired_*`: paired t interval (only for pairs among RMA / RMA (true z) / RMA (nominal z), which are evaluations of the same trained models).

| pair | metric | diff | welch_lo | welch_hi | n_a | n_b | paired_lo | paired_hi |
|---|---|---|---|---|---|---|---|---|
| RMA − History-MLP (learned encoder) | return | 312.8 | 238.8 | 386.8 | 20 | 20 |  |  |
| RMA − History-MLP (learned encoder) | length | 108.2 | 82.7 | 133.8 | 20 | 20 |  |  |
| RMA − History-MLP (learned encoder) | fall | -0.080 | -0.105 | -0.055 | 20 | 20 |  |  |
| RMA − History-MLP (learned encoder) | return_per_step | 0.102 | 0.063 | 0.141 | 20 | 20 |  |  |
| RMA − History-MLP (frozen encoder) | return | 214.7 | 97.6 | 331.8 | 20 | 20 |  |  |
| RMA − History-MLP (frozen encoder) | length | 63.5 | 20.7 | 106.3 | 20 | 20 |  |  |
| RMA − History-MLP (frozen encoder) | fall | -0.054 | -0.087 | -0.021 | 20 | 20 |  |  |
| RMA − History-MLP (frozen encoder) | return_per_step | 0.184 | 0.124 | 0.245 | 20 | 20 |  |  |
| RMA − DR | return | 65.2 | -112.9 | 243.2 | 20 | 20 |  |  |
| RMA − DR | length | 17.3 | -45.1 | 79.7 | 20 | 20 |  |  |
| RMA − DR | fall | -0.009 | -0.066 | 0.047 | 20 | 20 |  |  |
| RMA − DR | return_per_step | 0.147 | 0.104 | 0.190 | 20 | 20 |  |  |
| History-MLP (frozen encoder) − History-MLP (learned encoder) | return | 98.1 | -7.689 | 203.8 | 20 | 20 |  |  |
| History-MLP (frozen encoder) − History-MLP (learned encoder) | length | 44.8 | 5.508 | 84.0 | 20 | 20 |  |  |
| History-MLP (frozen encoder) − History-MLP (learned encoder) | fall | -0.026 | -0.050 | -0.002 | 20 | 20 |  |  |
| History-MLP (frozen encoder) − History-MLP (learned encoder) | return_per_step | -0.083 | -0.147 | -0.018 | 20 | 20 |  |  |
| History-MLP (frozen encoder) − DR | return | -149.6 | -340.7 | 41.6 | 20 | 20 |  |  |
| History-MLP (frozen encoder) − DR | length | -46.2 | -114.4 | 22.0 | 20 | 20 |  |  |
| History-MLP (frozen encoder) − DR | fall | 0.045 | -0.012 | 0.101 | 20 | 20 |  |  |
| History-MLP (frozen encoder) − DR | return_per_step | -0.037 | -0.104 | 0.030 | 20 | 20 |  |  |
| History-MLP (learned encoder) − DR | return | -247.6 | -419.0 | -76.2 | 20 | 20 |  |  |
| History-MLP (learned encoder) − DR | length | -91.0 | -151.1 | -30.8 | 20 | 20 |  |  |
| History-MLP (learned encoder) − DR | fall | 0.071 | 0.018 | 0.123 | 20 | 20 |  |  |
| History-MLP (learned encoder) − DR | return_per_step | 0.045 | -0.004 | 0.095 | 20 | 20 |  |  |
| Oracle − DR | return | 95.0 | -85.8 | 275.9 | 20 | 20 |  |  |
| Oracle − DR | length | 34.9 | -28.3 | 98.1 | 20 | 20 |  |  |
| Oracle − DR | fall | -0.048 | -0.107 | 0.011 | 20 | 20 |  |  |
| Oracle − DR | return_per_step | 0.103 | 0.047 | 0.159 | 20 | 20 |  |  |
| Oracle − RMA | return | 29.9 | -66.8 | 126.6 | 20 | 20 |  |  |
| Oracle − RMA | length | 17.6 | -15.3 | 50.5 | 20 | 20 |  |  |
| Oracle − RMA | fall | -0.038 | -0.077 | 0.000 | 20 | 20 |  |  |
| Oracle − RMA | return_per_step | -0.044 | -0.092 | 0.004 | 20 | 20 |  |  |
| RMA (true z) − RMA | return | 72.3 | -28.7 | 173.4 | 20 | 20 | 33.4 | 111.3 |
| RMA (true z) − RMA | length | 23.7 | -9.978 | 57.4 | 20 | 20 | 11.2 | 36.2 |
| RMA (true z) − RMA | fall | -0.022 | -0.060 | 0.016 | 20 | 20 | -0.040 | -0.004 |
| RMA (true z) − RMA | return_per_step | 0.021 | -0.013 | 0.054 | 20 | 20 | 0.004 | 0.037 |
| RMA (true z) − RMA (nominal z) | return | 439.6 | 344.2 | 535.0 | 20 | 20 | 375.3 | 503.8 |
| RMA (true z) − RMA (nominal z) | length | 161.3 | 131.1 | 191.4 | 20 | 20 | 137.4 | 185.2 |
| RMA (true z) − RMA (nominal z) | fall | -0.078 | -0.111 | -0.044 | 20 | 20 | -0.106 | -0.049 |
| RMA (true z) − RMA (nominal z) | return_per_step | 0.070 | 0.030 | 0.109 | 20 | 20 | 0.050 | 0.090 |

Note: 40 intervals are reported (10 comparisons x 4 metrics) and **no multiple-comparison correction** is applied; with unadjusted 95% intervals about 5% are expected to exclude 0 by chance.
