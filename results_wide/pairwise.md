# Pairwise comparisons (seed level)

Difference of seed-level means (training-range evaluation). `welch_*`: Welch t 95% interval over independent seeds. `paired_*`: paired t interval (only for pairs among RMA / RMA (true z) / RMA (nominal z), which are evaluations of the same trained models).

| pair | metric | diff | welch_lo | welch_hi | n_a | n_b | paired_lo | paired_hi |
|---|---|---|---|---|---|---|---|---|
| DR − Nominal | return | 181.4 | 36.4 | 326.4 | 10 | 10 |  |  |
| DR − Nominal | length | 74.0 | 29.1 | 118.8 | 10 | 10 |  |  |
| DR − Nominal | fall | 0.004 | -0.018 | 0.026 | 10 | 10 |  |  |
| DR − Nominal | return_per_step | 0.076 | -0.135 | 0.287 | 10 | 10 |  |  |
| RMA − DR | return | 81.6 | -41.9 | 205.0 | 10 | 10 |  |  |
| RMA − DR | length | 19.8 | -21.1 | 60.8 | 10 | 10 |  |  |
| RMA − DR | fall | -0.010 | -0.032 | 0.012 | 10 | 10 |  |  |
| RMA − DR | return_per_step | 0.177 | 0.074 | 0.280 | 10 | 10 |  |  |
| Oracle − DR | return | 134.5 | 9.737 | 259.2 | 10 | 10 |  |  |
| Oracle − DR | length | 38.0 | -4.023 | 80.1 | 10 | 10 |  |  |
| Oracle − DR | fall | -0.019 | -0.048 | 0.010 | 10 | 10 |  |  |
| Oracle − DR | return_per_step | 0.193 | 0.094 | 0.292 | 10 | 10 |  |  |
| Oracle − RMA | return | 52.9 | -30.5 | 136.3 | 10 | 10 |  |  |
| Oracle − RMA | length | 18.2 | -10.0 | 46.4 | 10 | 10 |  |  |
| Oracle − RMA | fall | -0.009 | -0.037 | 0.019 | 10 | 10 |  |  |
| Oracle − RMA | return_per_step | 0.016 | -0.035 | 0.067 | 10 | 10 |  |  |
| RMA − History-MLP (learned encoder) | return | 145.4 | 77.9 | 212.9 | 10 | 10 |  |  |
| RMA − History-MLP (learned encoder) | length | 49.6 | 27.8 | 71.4 | 10 | 10 |  |  |
| RMA − History-MLP (learned encoder) | fall | -0.023 | -0.039 | -0.007 | 10 | 10 |  |  |
| RMA − History-MLP (learned encoder) | return_per_step | 0.063 | -0.009 | 0.134 | 10 | 10 |  |  |
| RMA − History-MLP (frozen encoder) | return | 15.9 | -108.5 | 140.4 | 10 | 10 |  |  |
| RMA − History-MLP (frozen encoder) | length | 3.913 | -34.0 | 41.8 | 10 | 10 |  |  |
| RMA − History-MLP (frozen encoder) | fall | -0.010 | -0.036 | 0.016 | 10 | 10 |  |  |
| RMA − History-MLP (frozen encoder) | return_per_step | 0.114 | 0.042 | 0.185 | 10 | 10 |  |  |
| History-MLP (learned encoder) − DR | return | -63.8 | -181.0 | 53.3 | 10 | 10 |  |  |
| History-MLP (learned encoder) − DR | length | -29.8 | -68.8 | 9.314 | 10 | 10 |  |  |
| History-MLP (learned encoder) − DR | fall | 0.013 | -0.005 | 0.031 | 10 | 10 |  |  |
| History-MLP (learned encoder) − DR | return_per_step | 0.114 | 0.006 | 0.222 | 10 | 10 |  |  |
| History-MLP (frozen encoder) − DR | return | 65.6 | -85.5 | 216.7 | 10 | 10 |  |  |
| History-MLP (frozen encoder) − DR | length | 15.9 | -32.1 | 64.0 | 10 | 10 |  |  |
| History-MLP (frozen encoder) − DR | fall | 0.000 | -0.027 | 0.027 | 10 | 10 |  |  |
| History-MLP (frozen encoder) − DR | return_per_step | 0.063 | -0.045 | 0.171 | 10 | 10 |  |  |
| History-MLP (frozen encoder) − History-MLP (learned encoder) | return | 129.5 | 11.3 | 247.6 | 10 | 10 |  |  |
| History-MLP (frozen encoder) − History-MLP (learned encoder) | length | 45.7 | 9.887 | 81.5 | 10 | 10 |  |  |
| History-MLP (frozen encoder) − History-MLP (learned encoder) | fall | -0.013 | -0.036 | 0.010 | 10 | 10 |  |  |
| History-MLP (frozen encoder) − History-MLP (learned encoder) | return_per_step | -0.051 | -0.131 | 0.029 | 10 | 10 |  |  |
| RMA (true z) − RMA | return | 104.0 | -14.4 | 222.4 | 10 | 10 | 39.0 | 169.0 |
| RMA (true z) − RMA | length | 31.5 | -4.186 | 67.2 | 10 | 10 | 12.5 | 50.5 |
| RMA (true z) − RMA | fall | -0.018 | -0.045 | 0.009 | 10 | 10 | -0.032 | -0.004 |
| RMA (true z) − RMA | return_per_step | 0.057 | -0.015 | 0.128 | 10 | 10 | 0.008 | 0.106 |
| RMA − RMA (nominal z) | return | 119.0 | 35.5 | 202.4 | 10 | 10 | 61.6 | 176.4 |
| RMA − RMA (nominal z) | length | 47.3 | 22.4 | 72.2 | 10 | 10 | 31.0 | 63.6 |
| RMA − RMA (nominal z) | fall | -0.004 | -0.028 | 0.020 | 10 | 10 | -0.019 | 0.011 |
| RMA − RMA (nominal z) | return_per_step | 0.028 | -0.040 | 0.097 | 10 | 10 | -0.009 | 0.066 |
| RMA (true z) − RMA (nominal z) | return | 223.0 | 103.2 | 342.7 | 10 | 10 | 148.0 | 298.0 |
| RMA (true z) − RMA (nominal z) | length | 78.8 | 43.8 | 113.9 | 10 | 10 | 55.6 | 102.1 |
| RMA (true z) − RMA (nominal z) | fall | -0.022 | -0.051 | 0.007 | 10 | 10 | -0.040 | -0.004 |
| RMA (true z) − RMA (nominal z) | return_per_step | 0.085 | 0.008 | 0.163 | 10 | 10 | 0.041 | 0.130 |

Note: 48 intervals are reported (12 comparisons x 4 metrics) and **no multiple-comparison correction** is applied; with unadjusted 95% intervals about 5% are expected to exclude 0 by chance.
