# Normalized score (return)

score(M) = (mean_M − mean_DR) / (mean_Oracle − mean_DR), with seed-level means of the return over all 50 training-range parameter sets. 0 = DR, 1 = Oracle. Interval: percentile bootstrap with 10000 replicates, resampling the seeds of M, DR and Oracle independently.

**Denominator** Oracle − DR = 95.049, bootstrap 95% interval [-73.677, 255.974]; fraction of bootstrap denominators with |value| < 10% of the point value: 0.047. Status: **UNSTABLE denominator: ratio intervals are unreliable**.

| Method | Seeds | Score | Bootstrap 95% interval | Note |
|---|---|---|---|---|
| History-MLP (learned encoder) | 20 | -2.605 | [-32.693, 30.880] | denominator unstable, ratio interval unreliable |
| History-MLP (frozen encoder) | 20 | -1.573 | [-21.960, 21.764] | denominator unstable, ratio interval unreliable |
| RMA | 20 | 0.686 | [-2.763, 4.551] | denominator unstable, ratio interval unreliable |
| RMA (true z) | 20 | 1.447 | [-5.055, 7.926] | denominator unstable, ratio interval unreliable |
| RMA (nominal z) | 20 | -3.178 | [-39.130, 37.339] | denominator unstable, ratio interval unreliable |

