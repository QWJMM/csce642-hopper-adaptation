# PPO target_kl early stopping (from progress.csv)

Settings read from every run's config.yaml: update_epochs = 10, target_kl = 0.02. Inputs: `nominal`: `runs\headroom_2m\wide_gain_mass\nominal`, `dr`: `runs\headroom_2m\wide_gain_mass\dr`, `oracle`: `runs\headroom_2m\wide_gain_mass\oracle`, `history_mlp`: `runs\headroom_2m\wide_gain_mass\history_mlp`, `hmlp_frozen`: `runs\headroom_2m\wide_gain_mass\history_mlp_frozen`, `rma`: `runs\headroom_2m\wide_gain_mass\rma`.

Per seed: early-stop fraction = share of PPO iterations with `epochs_done < update_epochs`; mean epochs done; proxy = share of iterations with `approx_kl > target_kl` (the only quantity available for the old Mac runs; it also counts a crossing in the final epoch, which is not an early stop). Cells: mean over seeds with a t 95% interval over seeds. An iteration is assigned to the window containing its global_step (window (lo, hi]).
RMA: phase 1 only (PPO with the true z; phase1_env_steps in config: [1499136]); phase 2 is not a PPO update. RMA's 1.5-2.0M window is therefore empty (n/a).

## Whole run

| Method | Seeds | Early-stop fraction | Mean epochs done | Proxy: approx_kl > target_kl | Proxy agrees with actual |
|---|---|---|---|---|---|
| Nominal | 10 | 0.341 [0.300, 0.381] | 8.55 [8.34, 8.76] | 0.388 [0.346, 0.429] | 0.953 [0.948, 0.958] |
| DR | 10 | 0.219 [0.169, 0.269] | 9.22 [9.01, 9.43] | 0.265 [0.213, 0.317] | 0.954 [0.948, 0.960] |
| Oracle | 10 | 0.323 [0.264, 0.383] | 8.84 [8.58, 9.10] | 0.387 [0.329, 0.445] | 0.937 [0.932, 0.941] |
| History-MLP (learned encoder) | 10 | 0.916 [0.913, 0.920] | 3.61 [3.53, 3.70] | 0.926 [0.923, 0.929] | 0.991 [0.988, 0.993] |
| History-MLP (frozen encoder) | 10 | 0.174 [0.122, 0.226] | 9.40 [9.22, 9.59] | 0.220 [0.160, 0.281] | 0.954 [0.943, 0.965] |
| RMA | 10 | 0.290 [0.276, 0.303] | 8.93 [8.88, 8.98] | 0.348 [0.330, 0.366] | 0.942 [0.933, 0.950] |

## Early-stop fraction by training phase

| Method | 0-0.5M | 0.5-1.0M | 1.0-1.5M | 1.5-2.0M |
|---|---|---|---|---|
| Nominal | 0.259 [0.221, 0.297] | 0.627 [0.552, 0.702] | 0.449 [0.385, 0.512] | 0.028 [0.017, 0.039] |
| DR | 0.089 [0.061, 0.116] | 0.423 [0.328, 0.518] | 0.334 [0.243, 0.424] | 0.030 [0.017, 0.043] |
| Oracle | 0.185 [0.136, 0.234] | 0.596 [0.476, 0.717] | 0.468 [0.392, 0.544] | 0.044 [0.025, 0.063] |
| History-MLP (learned encoder) | 0.978 [0.971, 0.985] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.688 [0.672, 0.704] |
| History-MLP (frozen encoder) | 0.063 [0.041, 0.085] | 0.340 [0.234, 0.446] | 0.276 [0.190, 0.362] | 0.018 [0.010, 0.027] |
| RMA | 0.334 [0.290, 0.378] | 0.478 [0.435, 0.522] | 0.057 [0.042, 0.071] | n/a |

## Mean epochs done by training phase

| Method | 0-0.5M | 0.5-1.0M | 1.0-1.5M | 1.5-2.0M |
|---|---|---|---|---|
| Nominal | 8.95 [8.79, 9.12] | 7.21 [6.79, 7.64] | 8.13 [7.79, 8.48] | 9.91 [9.88, 9.94] |
| DR | 9.70 [9.60, 9.80] | 8.45 [8.05, 8.85] | 8.82 [8.41, 9.22] | 9.91 [9.88, 9.95] |
| Oracle | 9.38 [9.21, 9.54] | 7.74 [7.16, 8.31] | 8.38 [8.05, 8.72] | 9.87 [9.81, 9.92] |
| History-MLP (learned encoder) | 2.69 [2.60, 2.78] | 2.27 [2.20, 2.35] | 2.86 [2.72, 3.00] | 6.63 [6.49, 6.77] |
| History-MLP (frozen encoder) | 9.80 [9.73, 9.87] | 8.79 [8.38, 9.19] | 9.08 [8.79, 9.37] | 9.94 [9.92, 9.97] |
| RMA | 8.74 [8.58, 8.90] | 8.23 [8.09, 8.37] | 9.83 [9.78, 9.88] | n/a |

## Proxy (approx_kl > target_kl) by training phase

| Method | 0-0.5M | 0.5-1.0M | 1.0-1.5M | 1.5-2.0M |
|---|---|---|---|---|
| Nominal | 0.302 [0.256, 0.349] | 0.701 [0.629, 0.774] | 0.508 [0.447, 0.569] | 0.038 [0.029, 0.048] |
| DR | 0.108 [0.080, 0.135] | 0.496 [0.400, 0.593] | 0.418 [0.324, 0.512] | 0.038 [0.021, 0.055] |
| Oracle | 0.225 [0.171, 0.279] | 0.686 [0.569, 0.803] | 0.575 [0.504, 0.646] | 0.061 [0.041, 0.082] |
| History-MLP (learned encoder) | 0.980 [0.974, 0.986] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.723 [0.708, 0.739] |
| History-MLP (frozen encoder) | 0.084 [0.060, 0.109] | 0.414 [0.299, 0.528] | 0.357 [0.252, 0.462] | 0.027 [0.015, 0.039] |
| RMA | 0.400 [0.357, 0.443] | 0.564 [0.520, 0.609] | 0.080 [0.058, 0.102] | n/a |

## Pairwise comparisons (Welch t 95% interval over seeds)

| pair | window | quantity | diff | welch_lo | welch_hi | n_a | n_b | excludes 0 |
|---|---|---|---|---|---|---|---|---|
| History-MLP (learned encoder) − DR | all | early_stop_frac | 0.698 | 0.648 | 0.748 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | all | mean_epochs_done | -5.606 | -5.824 | -5.388 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | all | kl_proxy_frac | 0.661 | 0.609 | 0.713 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | all | proxy_agreement | 0.037 | 0.031 | 0.043 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | 0-0.5M | early_stop_frac | 0.889 | 0.861 | 0.917 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | 0-0.5M | mean_epochs_done | -7.013 | -7.141 | -6.884 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | 0-0.5M | kl_proxy_frac | 0.872 | 0.844 | 0.900 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | 0-0.5M | proxy_agreement | 0.017 | 0.009 | 0.025 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | 0.5-1.0M | early_stop_frac | 0.577 | 0.482 | 0.672 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | 0.5-1.0M | mean_epochs_done | -6.175 | -6.580 | -5.769 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | 0.5-1.0M | kl_proxy_frac | 0.504 | 0.407 | 0.600 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | 0.5-1.0M | proxy_agreement | 0.073 | 0.054 | 0.092 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | 1.0-1.5M | early_stop_frac | 0.666 | 0.576 | 0.757 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | 1.0-1.5M | mean_epochs_done | -5.955 | -6.372 | -5.537 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | 1.0-1.5M | kl_proxy_frac | 0.582 | 0.488 | 0.676 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | 1.0-1.5M | proxy_agreement | 0.084 | 0.075 | 0.094 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | 1.5-2.0M | early_stop_frac | 0.658 | 0.639 | 0.677 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | 1.5-2.0M | mean_epochs_done | -3.284 | -3.423 | -3.145 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | 1.5-2.0M | kl_proxy_frac | 0.686 | 0.664 | 0.707 | 10 | 10 | yes |
| History-MLP (learned encoder) − DR | 1.5-2.0M | proxy_agreement | -0.027 | -0.038 | -0.017 | 10 | 10 | yes |
| History-MLP (frozen encoder) − DR | all | early_stop_frac | -0.044 | -0.111 | 0.022 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | all | mean_epochs_done | 0.182 | -0.079 | 0.443 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | all | kl_proxy_frac | -0.044 | -0.119 | 0.030 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | all | proxy_agreement | -0.000 | -0.012 | 0.012 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | 0-0.5M | early_stop_frac | -0.026 | -0.059 | 0.007 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | 0-0.5M | mean_epochs_done | 0.098 | -0.020 | 0.216 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | 0-0.5M | kl_proxy_frac | -0.023 | -0.057 | 0.011 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | 0-0.5M | proxy_agreement | -0.002 | -0.012 | 0.007 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | 0.5-1.0M | early_stop_frac | -0.083 | -0.215 | 0.049 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | 0.5-1.0M | mean_epochs_done | 0.339 | -0.189 | 0.867 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | 0.5-1.0M | kl_proxy_frac | -0.083 | -0.222 | 0.057 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | 0.5-1.0M | proxy_agreement | -0.000 | -0.024 | 0.023 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | 1.0-1.5M | early_stop_frac | -0.057 | -0.173 | 0.058 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | 1.0-1.5M | mean_epochs_done | 0.263 | -0.203 | 0.729 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | 1.0-1.5M | kl_proxy_frac | -0.061 | -0.192 | 0.070 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | 1.0-1.5M | proxy_agreement | 0.004 | -0.021 | 0.028 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | 1.5-2.0M | early_stop_frac | -0.011 | -0.026 | 0.003 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | 1.5-2.0M | mean_epochs_done | 0.028 | -0.015 | 0.071 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | 1.5-2.0M | kl_proxy_frac | -0.011 | -0.030 | 0.009 | 10 | 10 | no |
| History-MLP (frozen encoder) − DR | 1.5-2.0M | proxy_agreement | -0.001 | -0.009 | 0.007 | 10 | 10 | no |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | all | early_stop_frac | 0.742 | 0.690 | 0.794 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | all | mean_epochs_done | -5.788 | -5.985 | -5.591 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | all | kl_proxy_frac | 0.705 | 0.645 | 0.766 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | all | proxy_agreement | 0.037 | 0.026 | 0.048 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 0-0.5M | early_stop_frac | 0.915 | 0.892 | 0.937 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 0-0.5M | mean_epochs_done | -7.111 | -7.218 | -7.004 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 0-0.5M | kl_proxy_frac | 0.895 | 0.871 | 0.920 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 0-0.5M | proxy_agreement | 0.019 | 0.013 | 0.026 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 0.5-1.0M | early_stop_frac | 0.660 | 0.554 | 0.766 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 0.5-1.0M | mean_epochs_done | -6.514 | -6.919 | -6.108 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 0.5-1.0M | kl_proxy_frac | 0.586 | 0.472 | 0.701 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 0.5-1.0M | proxy_agreement | 0.074 | 0.057 | 0.091 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 1.0-1.5M | early_stop_frac | 0.724 | 0.638 | 0.810 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 1.0-1.5M | mean_epochs_done | -6.218 | -6.524 | -5.912 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 1.0-1.5M | kl_proxy_frac | 0.643 | 0.538 | 0.748 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 1.0-1.5M | proxy_agreement | 0.081 | 0.057 | 0.105 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 1.5-2.0M | early_stop_frac | 0.670 | 0.652 | 0.687 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 1.5-2.0M | mean_epochs_done | -3.311 | -3.449 | -3.174 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 1.5-2.0M | kl_proxy_frac | 0.696 | 0.678 | 0.714 | 10 | 10 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 1.5-2.0M | proxy_agreement | -0.027 | -0.038 | -0.015 | 10 | 10 | yes |

60 unadjusted intervals; no multiple-comparison correction.
