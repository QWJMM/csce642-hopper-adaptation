# Linear probes for dynamics parameters (auto-generated)

- root: `runs/hmlp_frozen`; parameter sets: 50; episodes per set: 2 (same episode seeds as the official evaluation); samples with t >= 50; e has 5 dims: gain_thigh_joint, gain_leg_joint, gain_foot_joint, mass, friction.
- probe: ridge on standardized features (training-set statistics); penalty chosen by an inner group-CV over training parameter sets; outer 5-fold CV over parameter sets (10-10 of 50 sets held out per fold), out-of-fold R^2 per dimension (normalized e units). One probe per seed; seeds are then aggregated. `r2_mean` averages the 5 parameter dimensions.
- R^2 is across parameter sets (e is constant within an episode); longer episodes contribute more samples.

## R^2 by feature and parameter (mean over seeds)

           feature  n_seeds  samples_total  samples_per_seed_min  param_sets_min  r2_gain_thigh_joint  r2_gain_leg_joint  r2_gain_foot_joint   r2_mass  r2_friction   r2_mean  mse_mean
 hmlp_frozen_actor       20         494035                 10491              50            -0.042430          -0.019768            0.075485 -0.037704    -0.039440 -0.012772  0.302016
hmlp_frozen_critic       20         494035                 10491              50            -0.043824          -0.017453            0.084140 -0.037917    -0.037576 -0.010526  0.301387
        random_enc       20         494035                 10491              50            -0.031383          -0.019536            0.095931 -0.036555    -0.045501 -0.007409  0.300110
       raw_history       20         494035                 10491              50            -0.097851           0.079140            0.631278 -0.005755     0.117768  0.144916  0.260770

## Mean R^2 and MSE with t 95% intervals over seeds

           feature   r2_mean  r2_mean_lo  r2_mean_hi  mse_mean  mse_mean_lo  mse_mean_hi
 hmlp_frozen_actor -0.012772   -0.020000   -0.005543  0.302016     0.296392     0.307640
hmlp_frozen_critic -0.010526   -0.017200   -0.003851  0.301387     0.295807     0.306967
        random_enc -0.007409   -0.014948    0.000131  0.300110     0.293138     0.307082
       raw_history  0.144916    0.120926    0.168906  0.260770     0.251500     0.270039

## Comparisons (mean R^2 over dimensions)

- `hmlp_actor - random_enc` (paired): did training make the encoder extract more parameter information than a random encoder of the same architecture?
- `rma_zhat - hmlp_actor` (Welch): RMA's supervised z_hat vs the RL-trained encoder (different models and different visited states).
- `raw_history - hmlp_actor` (paired): how much linearly readable information is in the history window itself, relative to what the encoder kept.
- `rma_raw_history - raw_history` (Welch): the same raw window, but on RMA's own rollouts vs History-MLP's rollouts -- are the states RMA visits easier to decode e from?

                     comparison                  test      diff        lo       hi  n
 hmlp_frozen_actor - random_enc paired t (same seeds) -0.005363 -0.012615 0.001889 20
raw_history - hmlp_frozen_actor paired t (same seeds)  0.157687  0.133360 0.182015 20

## By time within episode (same probes; scored per bin)

           feature       bin  n_seeds   r2_mean  mse_mean  samples_total
 hmlp_frozen_actor [100,200)       20 -0.017965  0.321756         165369
 hmlp_frozen_actor [200,inf)       20 -0.127289  0.262614         229111
 hmlp_frozen_actor  [50,100)       20 -0.033448  0.337811          99555
hmlp_frozen_critic [100,200)       20 -0.016974  0.321348         165369
hmlp_frozen_critic [200,inf)       20 -0.136440  0.263491         229111
hmlp_frozen_critic  [50,100)       20 -0.033630  0.337943          99555
        random_enc [100,200)       20 -0.016879  0.321031         165369
        random_enc [200,inf)       20 -0.115130  0.260368         229111
        random_enc  [50,100)       20 -0.033367  0.337110          99555
       raw_history [100,200)       20  0.141784  0.276481         165369
       raw_history [200,inf)       20 -0.024594  0.247096         229111
       raw_history  [50,100)       20  0.163357  0.274781          99555

Sample counts: see `samples_total` / `samples_per_seed_min` above and per seed in `probe_per_seed.csv`. Hopper episodes often end early, so later bins contain fewer samples and fewer parameter sets.
