# Normalized score (return)

score(M) = (mean_M − mean_DR) / (mean_Oracle − mean_DR), with seed-level means of the return over all 50 training-range parameter sets. 0 = DR, 1 = Oracle. Interval: percentile bootstrap with 10000 replicates, resampling the seeds of M, DR and Oracle independently.

**Denominator** Oracle − DR = 134.487, bootstrap 95% interval [21.655, 236.890]; fraction of bootstrap denominators with |value| < 10% of the point value: 0.013. Status: stable (95% interval excludes 0 and < 5% of bootstrap denominators are near 0).

| Method | Seeds | Score | Bootstrap 95% interval | Note |
|---|---|---|---|---|
| History-MLP (learned encoder) | 10 | -0.475 | [-4.569, 0.165] |  |
| History-MLP (frozen encoder) | 10 | 0.488 | [-1.279, 1.534] |  |
| RMA | 10 | 0.606 | [-0.506, 1.291] |  |
| RMA (true z) | 10 | 1.380 | [0.513, 3.724] |  |
| RMA (nominal z) | 10 | -0.278 | [-3.879, 0.382] |  |

