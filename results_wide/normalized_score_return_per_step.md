# Normalized score (return per step)

score(M) = (mean_M − mean_DR) / (mean_Oracle − mean_DR), with seed-level means of the return per step over all 50 training-range parameter sets. 0 = DR, 1 = Oracle. Interval: percentile bootstrap with 10000 replicates, resampling the seeds of M, DR and Oracle independently.

**Denominator** Oracle − DR = 0.193, bootstrap 95% interval [0.114, 0.279]; fraction of bootstrap denominators with |value| < 10% of the point value: 0.000. Status: stable (95% interval excludes 0 and < 5% of bootstrap denominators are near 0).

| Method | Seeds | Score | Bootstrap 95% interval | Note |
|---|---|---|---|---|
| History-MLP (learned encoder) | 10 | 0.593 | [0.172, 0.876] |  |
| History-MLP (frozen encoder) | 10 | 0.327 | [-0.210, 0.648] |  |
| RMA | 10 | 0.918 | [0.664, 1.160] |  |
| RMA (true z) | 10 | 1.213 | [0.920, 1.602] |  |
| RMA (nominal z) | 10 | 0.770 | [0.425, 1.023] |  |

