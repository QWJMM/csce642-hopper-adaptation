# PPO target_kl early stopping (from progress.csv)

Settings read from every run's config.yaml: update_epochs = 10, target_kl = 0.02. Inputs: `nominal`: `runs\screen_hopper\nominal`, `dr`: `runs\screen_hopper\dr`, `oracle`: `runs\screen_hopper\oracle`, `history_mlp`: `runs\screen_hopper\history_mlp`, `hmlp_frozen`: `runs\hmlp_frozen\history_mlp_frozen`, `rma`: `runs\screen_hopper\rma`.

Per seed: early-stop fraction = share of PPO iterations with `epochs_done < update_epochs`; mean epochs done; proxy = share of iterations with `approx_kl > target_kl` (the only quantity available for the old Mac runs; it also counts a crossing in the final epoch, which is not an early stop). Cells: mean over seeds with a t 95% interval over seeds. An iteration is assigned to the window containing its global_step (window (lo, hi]).
RMA: phase 1 only (PPO with the true z; phase1_env_steps in config: [1499136]); phase 2 is not a PPO update. RMA's 1.5-2.0M window is therefore empty (n/a).

## Whole run

| Method | Seeds | Early-stop fraction | Mean epochs done | Proxy: approx_kl > target_kl | Proxy agrees with actual |
|---|---|---|---|---|---|
| Nominal | 20 | 0.342 [0.313, 0.370] | 8.50 [8.36, 8.65] | 0.387 [0.357, 0.416] | 0.955 [0.952, 0.958] |
| DR | 20 | 0.181 [0.155, 0.207] | 9.36 [9.26, 9.47] | 0.223 [0.192, 0.253] | 0.959 [0.952, 0.965] |
| Oracle | 20 | 0.345 [0.322, 0.368] | 8.71 [8.60, 8.83] | 0.406 [0.382, 0.431] | 0.939 [0.934, 0.943] |
| History-MLP (learned encoder) | 20 | 0.914 [0.909, 0.919] | 3.66 [3.59, 3.73] | 0.924 [0.919, 0.928] | 0.990 [0.988, 0.991] |
| History-MLP (frozen encoder) | 20 | 0.196 [0.171, 0.222] | 9.32 [9.22, 9.43] | 0.239 [0.210, 0.268] | 0.958 [0.953, 0.962] |
| RMA | 20 | 0.311 [0.292, 0.330] | 8.83 [8.74, 8.92] | 0.367 [0.347, 0.387] | 0.944 [0.940, 0.948] |

## Early-stop fraction by training phase

| Method | 0-0.5M | 0.5-1.0M | 1.0-1.5M | 1.5-2.0M |
|---|---|---|---|---|
| Nominal | 0.244 [0.219, 0.270] | 0.645 [0.595, 0.696] | 0.440 [0.395, 0.485] | 0.037 [0.025, 0.049] |
| DR | 0.097 [0.072, 0.121] | 0.375 [0.319, 0.430] | 0.236 [0.194, 0.278] | 0.017 [0.010, 0.025] |
| Oracle | 0.218 [0.191, 0.245] | 0.656 [0.612, 0.700] | 0.464 [0.418, 0.509] | 0.041 [0.033, 0.050] |
| History-MLP (learned encoder) | 0.978 [0.975, 0.981] | 1.000 [1.000, 1.000] | 1.000 [0.999, 1.000] | 0.677 [0.658, 0.695] |
| History-MLP (frozen encoder) | 0.087 [0.075, 0.100] | 0.378 [0.329, 0.427] | 0.301 [0.251, 0.351] | 0.019 [0.013, 0.026] |
| RMA | 0.383 [0.351, 0.415] | 0.492 [0.456, 0.527] | 0.058 [0.045, 0.071] | n/a |

## Mean epochs done by training phase

| Method | 0-0.5M | 0.5-1.0M | 1.0-1.5M | 1.5-2.0M |
|---|---|---|---|---|
| Nominal | 9.00 [8.89, 9.11] | 7.04 [6.75, 7.33] | 8.10 [7.85, 8.35] | 9.87 [9.83, 9.91] |
| DR | 9.67 [9.58, 9.76] | 8.61 [8.36, 8.87] | 9.22 [9.07, 9.37] | 9.95 [9.94, 9.97] |
| Oracle | 9.20 [9.07, 9.34] | 7.38 [7.13, 7.62] | 8.39 [8.22, 8.57] | 9.88 [9.86, 9.91] |
| History-MLP (learned encoder) | 2.72 [2.65, 2.78] | 2.27 [2.21, 2.33] | 2.93 [2.81, 3.06] | 6.73 [6.58, 6.88] |
| History-MLP (frozen encoder) | 9.70 [9.66, 9.75] | 8.64 [8.42, 8.87] | 9.00 [8.81, 9.18] | 9.95 [9.93, 9.97] |
| RMA | 8.51 [8.36, 8.66] | 8.14 [7.97, 8.32] | 9.83 [9.78, 9.87] | n/a |

## Proxy (approx_kl > target_kl) by training phase

| Method | 0-0.5M | 0.5-1.0M | 1.0-1.5M | 1.5-2.0M |
|---|---|---|---|---|
| Nominal | 0.286 [0.256, 0.317] | 0.712 [0.664, 0.759] | 0.502 [0.457, 0.547] | 0.047 [0.033, 0.060] |
| DR | 0.122 [0.095, 0.148] | 0.448 [0.386, 0.510] | 0.298 [0.247, 0.350] | 0.023 [0.014, 0.032] |
| Oracle | 0.265 [0.238, 0.293] | 0.741 [0.702, 0.781] | 0.562 [0.510, 0.613] | 0.056 [0.044, 0.067] |
| History-MLP (learned encoder) | 0.982 [0.979, 0.985] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.713 [0.697, 0.729] |
| History-MLP (frozen encoder) | 0.108 [0.093, 0.123] | 0.452 [0.399, 0.505] | 0.369 [0.313, 0.426] | 0.027 [0.018, 0.035] |
| RMA | 0.443 [0.411, 0.475] | 0.581 [0.543, 0.620] | 0.077 [0.062, 0.092] | n/a |

## Pairwise comparisons (Welch t 95% interval over seeds)

| pair | window | quantity | diff | welch_lo | welch_hi | n_a | n_b | excludes 0 |
|---|---|---|---|---|---|---|---|---|
| History-MLP (learned encoder) − DR | all | early_stop_frac | 0.733 | 0.707 | 0.759 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | all | mean_epochs_done | -5.703 | -5.826 | -5.579 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | all | kl_proxy_frac | 0.701 | 0.671 | 0.732 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | all | proxy_agreement | 0.031 | 0.025 | 0.038 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | 0-0.5M | early_stop_frac | 0.882 | 0.857 | 0.907 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | 0-0.5M | mean_epochs_done | -6.954 | -7.066 | -6.842 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | 0-0.5M | kl_proxy_frac | 0.860 | 0.834 | 0.887 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | 0-0.5M | proxy_agreement | 0.021 | 0.015 | 0.027 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | 0.5-1.0M | early_stop_frac | 0.625 | 0.570 | 0.681 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | 0.5-1.0M | mean_epochs_done | -6.343 | -6.601 | -6.084 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | 0.5-1.0M | kl_proxy_frac | 0.552 | 0.490 | 0.614 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | 0.5-1.0M | proxy_agreement | 0.073 | 0.062 | 0.084 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | 1.0-1.5M | early_stop_frac | 0.764 | 0.722 | 0.806 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | 1.0-1.5M | mean_epochs_done | -6.285 | -6.475 | -6.095 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | 1.0-1.5M | kl_proxy_frac | 0.702 | 0.650 | 0.753 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | 1.0-1.5M | proxy_agreement | 0.062 | 0.050 | 0.074 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | 1.5-2.0M | early_stop_frac | 0.659 | 0.640 | 0.679 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | 1.5-2.0M | mean_epochs_done | -3.229 | -3.380 | -3.078 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | 1.5-2.0M | kl_proxy_frac | 0.691 | 0.672 | 0.709 | 20 | 20 | yes |
| History-MLP (learned encoder) − DR | 1.5-2.0M | proxy_agreement | -0.031 | -0.038 | -0.024 | 20 | 20 | yes |
| History-MLP (frozen encoder) − DR | all | early_stop_frac | 0.015 | -0.020 | 0.051 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | all | mean_epochs_done | -0.041 | -0.186 | 0.104 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | all | kl_proxy_frac | 0.016 | -0.024 | 0.057 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | all | proxy_agreement | -0.001 | -0.008 | 0.006 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | 0-0.5M | early_stop_frac | -0.009 | -0.037 | 0.018 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | 0-0.5M | mean_epochs_done | 0.033 | -0.070 | 0.136 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | 0-0.5M | kl_proxy_frac | -0.014 | -0.044 | 0.017 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | 0-0.5M | proxy_agreement | 0.004 | -0.002 | 0.011 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | 0.5-1.0M | early_stop_frac | 0.003 | -0.068 | 0.075 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | 0.5-1.0M | mean_epochs_done | 0.031 | -0.297 | 0.358 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | 0.5-1.0M | kl_proxy_frac | 0.004 | -0.075 | 0.083 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | 0.5-1.0M | proxy_agreement | -0.000 | -0.014 | 0.013 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | 1.0-1.5M | early_stop_frac | 0.065 | 0.002 | 0.129 | 20 | 20 | yes |
| History-MLP (frozen encoder) − DR | 1.0-1.5M | mean_epochs_done | -0.223 | -0.459 | 0.012 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | 1.0-1.5M | kl_proxy_frac | 0.071 | -0.003 | 0.145 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | 1.0-1.5M | proxy_agreement | -0.006 | -0.021 | 0.009 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | 1.5-2.0M | early_stop_frac | 0.002 | -0.007 | 0.012 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | 1.5-2.0M | mean_epochs_done | -0.005 | -0.033 | 0.024 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | 1.5-2.0M | kl_proxy_frac | 0.004 | -0.008 | 0.016 | 20 | 20 | no |
| History-MLP (frozen encoder) − DR | 1.5-2.0M | proxy_agreement | -0.002 | -0.006 | 0.002 | 20 | 20 | no |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | all | early_stop_frac | 0.717 | 0.691 | 0.743 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | all | mean_epochs_done | -5.662 | -5.784 | -5.539 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | all | kl_proxy_frac | 0.685 | 0.655 | 0.714 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | all | proxy_agreement | 0.032 | 0.028 | 0.037 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 0-0.5M | early_stop_frac | 0.891 | 0.878 | 0.904 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 0-0.5M | mean_epochs_done | -6.987 | -7.066 | -6.908 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 0-0.5M | kl_proxy_frac | 0.874 | 0.858 | 0.890 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 0-0.5M | proxy_agreement | 0.017 | 0.013 | 0.021 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 0.5-1.0M | early_stop_frac | 0.622 | 0.573 | 0.671 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 0.5-1.0M | mean_epochs_done | -6.373 | -6.604 | -6.142 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 0.5-1.0M | kl_proxy_frac | 0.548 | 0.495 | 0.601 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 0.5-1.0M | proxy_agreement | 0.074 | 0.066 | 0.081 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 1.0-1.5M | early_stop_frac | 0.699 | 0.648 | 0.749 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 1.0-1.5M | mean_epochs_done | -6.062 | -6.281 | -5.843 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 1.0-1.5M | kl_proxy_frac | 0.631 | 0.574 | 0.687 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 1.0-1.5M | proxy_agreement | 0.068 | 0.058 | 0.078 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 1.5-2.0M | early_stop_frac | 0.657 | 0.638 | 0.677 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 1.5-2.0M | mean_epochs_done | -3.225 | -3.376 | -3.074 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 1.5-2.0M | kl_proxy_frac | 0.686 | 0.668 | 0.704 | 20 | 20 | yes |
| History-MLP (learned encoder) − History-MLP (frozen encoder) | 1.5-2.0M | proxy_agreement | -0.029 | -0.036 | -0.022 | 20 | 20 | yes |

60 unadjusted intervals; no multiple-comparison correction.
