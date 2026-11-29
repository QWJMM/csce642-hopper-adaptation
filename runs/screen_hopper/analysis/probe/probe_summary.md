# Linear probes for dynamics parameters (auto-generated)

- root: `runs/screen_hopper`; parameter sets: 50; episodes per set: 2 (same episode seeds as the official evaluation); samples with t >= 50; e has 5 dims: gain_thigh_joint, gain_leg_joint, gain_foot_joint, mass, friction.
- probe: ridge on standardized features (training-set statistics); penalty chosen by an inner group-CV over training parameter sets; outer 5-fold CV over parameter sets (10-10 of 50 sets held out per fold), out-of-fold R^2 per dimension (normalized e units). One probe per seed; seeds are then aggregated. `r2_mean` averages the 5 parameter dimensions.
- R^2 is across parameter sets (e is constant within an episode); longer episodes contribute more samples.

## R^2 by feature and parameter (mean over seeds)

        feature  n_seeds  samples_total  samples_per_seed_min  param_sets_min  r2_gain_thigh_joint  r2_gain_leg_joint  r2_gain_foot_joint   r2_mass  r2_friction   r2_mean  mse_mean
     hmlp_actor       20         404514                 15304              50            -0.052673          -0.007782            0.062071 -0.028684    -0.060276 -0.017469  0.303657
    hmlp_critic       20         404514                 15304              50            -0.118588          -0.031948            0.288103 -0.026065    -0.013560  0.019588  0.295854
     random_enc       20         404514                 15304              50            -0.053119          -0.001849            0.067180 -0.026686    -0.064136 -0.015722  0.303178
    raw_history       20         404514                 15304              50            -0.148852           0.009164            0.603895  0.006922     0.061144  0.106455  0.273140
       rma_zhat       20         620997                 22398              50             0.818716           0.705088            0.894020  0.168618     0.758766  0.669042  0.087790
rma_raw_history       20         620997                 22398              50             0.173467           0.191297            0.765425  0.027320     0.254579  0.282417  0.209926

## Mean R^2 and MSE with t 95% intervals over seeds

        feature   r2_mean  r2_mean_lo  r2_mean_hi  mse_mean  mse_mean_lo  mse_mean_hi
     hmlp_actor -0.017469   -0.023686   -0.011251  0.303657     0.299546     0.307768
    hmlp_critic  0.019588    0.008156    0.031021  0.295854     0.290547     0.301162
     random_enc -0.015722   -0.022466   -0.008978  0.303178     0.298856     0.307500
    raw_history  0.106455    0.088711    0.124198  0.273140     0.267109     0.279171
       rma_zhat  0.669042    0.638816    0.699268  0.087790     0.079468     0.096112
rma_raw_history  0.282417    0.249866    0.314969  0.209926     0.196108     0.223743

## Comparisons (mean R^2 over dimensions)

- `hmlp_actor - random_enc` (paired): did training make the encoder extract more parameter information than a random encoder of the same architecture?
- `rma_zhat - hmlp_actor` (Welch): RMA's supervised z_hat vs the RL-trained encoder (different models and different visited states).
- `raw_history - hmlp_actor` (paired): how much linearly readable information is in the history window itself, relative to what the encoder kept.
- `rma_raw_history - raw_history` (Welch): the same raw window, but on RMA's own rollouts vs History-MLP's rollouts -- are the states RMA visits easier to decode e from?

                   comparison                       test      diff        lo       hi        n
      hmlp_actor - random_enc      paired t (same seeds) -0.001747 -0.009379 0.005885       20
        rma_zhat - hmlp_actor Welch t (different models)  0.686510  0.655814 0.717207 20 vs 20
     raw_history - hmlp_actor      paired t (same seeds)  0.123923  0.107675 0.140171       20
rma_raw_history - raw_history Welch t (different models)  0.175963  0.139756 0.212170 20 vs 20

## By time within episode (same probes; scored per bin)

        feature       bin  n_seeds   r2_mean  mse_mean  samples_total
     hmlp_actor [100,200)       20 -0.014426  0.320493         160726
     hmlp_actor [200,inf)       20 -0.110489  0.258603         143911
     hmlp_actor  [50,100)       20 -0.036805  0.339270          99877
    hmlp_critic [100,200)       20  0.010196  0.315643         160726
    hmlp_critic [200,inf)       20 -0.066657  0.252988         143911
    hmlp_critic  [50,100)       20  0.016666  0.323461          99877
     random_enc [100,200)       20 -0.012408  0.319857         160726
     random_enc [200,inf)       20 -0.096457  0.256702         143911
     random_enc  [50,100)       20 -0.040956  0.340748          99877
    raw_history [100,200)       20  0.115399  0.286258         160726
    raw_history [200,inf)       20 -0.040679  0.251777         143911
    raw_history  [50,100)       20  0.139896  0.282086          99877
rma_raw_history [100,200)       20  0.275468  0.231769         180313
rma_raw_history [200,inf)       20  0.237260  0.187602         341182
rma_raw_history  [50,100)       20  0.255367  0.241738          99502
       rma_zhat [100,200)       20  0.674055  0.094835         180313
       rma_zhat [200,inf)       20  0.640750  0.079679         341182
       rma_zhat  [50,100)       20  0.653921  0.101110          99502

Sample counts: see `samples_total` / `samples_per_seed_min` above and per seed in `probe_per_seed.csv`. Hopper episodes often end early, so later bins contain fewer samples and fewer parameter sets.
