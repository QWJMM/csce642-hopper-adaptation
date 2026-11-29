# Normalized score (return per step)

score(M) = (mean_M − mean_DR) / (mean_Oracle − mean_DR), with seed-level means of the return per step over all 50 training-range parameter sets. 0 = DR, 1 = Oracle. Interval: percentile bootstrap with 10000 replicates, resampling the seeds of M, DR and Oracle independently.

**Denominator** Oracle − DR = 0.103, bootstrap 95% interval [0.049, 0.155]; fraction of bootstrap denominators with |value| < 10% of the point value: 0.001. Status: stable (95% interval excludes 0 and < 5% of bootstrap denominators are near 0).

| Method | Seeds | Score | Bootstrap 95% interval | Note |
|---|---|---|---|---|
| History-MLP (learned encoder) | 20 | 0.439 | [-0.015, 0.915] |  |
| History-MLP (frozen encoder) | 20 | -0.364 | [-1.500, 0.212] |  |
| RMA | 20 | 1.428 | [1.003, 2.655] |  |
| RMA (true z) | 20 | 1.630 | [1.145, 3.042] |  |
| RMA (nominal z) | 20 | 0.953 | [0.566, 1.747] |  |

