# Figure captions

Captions of every figure in results_replication/. Each figure exists twice: `<name>.png/.pdf` with the caption embedded below the axes, and `<name>_nocap.png/.pdf` without it (for LaTeX, where the caption goes into \caption{...}). The text below is identical to the embedded caption.

## fig_learning_curves

Files: `fig_learning_curves.png`, `fig_learning_curves.pdf`, `fig_learning_curves_nocap.png`, `fig_learning_curves_nocap.pdf`

Training returns of the stochastic (sampled-action) policy on randomized dynamics, from progress.csv; these are NOT the deterministic evaluation returns of the main table. Each seed is averaged within 20k-step bins on a common grid; line = mean over seeds, band = t 95% interval over seeds. RMA: the solid curve is phase 1, trained with the TRUE z = mu(e) (privileged), so it is not directly comparable to the other methods; the dotted vertical line marks the end of phase 1 (from config). RMA phase 2 has no training-return record in progress.csv; its separate log (progress_phase2.csv) records returns of the frozen policy acting with DETERMINISTIC mean actions and z_hat (dashed), a different quantity.

## fig_kl_trigger

Files: `fig_kl_trigger.png`, `fig_kl_trigger.pdf`, `fig_kl_trigger_nocap.png`, `fig_kl_trigger_nocap.pdf`

Share of PPO iterations that stopped before update_epochs = 10 because approx_kl exceeded target_kl = 0.02, read directly from the logged epochs_done (no inference). Each seed is averaged within 100k-step bins; line = mean over seeds, band = t 95% interval over seeds. RMA: phase 1 only (PPO with the true z); phase 2 is not a PPO update. Whole-run and per-phase values, the approx_kl > target_kl proxy and Welch comparisons are in kl_early_stop.md. All runs use a linearly annealed learning rate (anneal_lr: true; logged rate 3.0e-04 at the first iteration and 3.1e-07 at the last of a 2M-step run), so the decline of the curves towards the end of training coincides with the shrinking update size and should not be read as a change in the methods' behaviour alone.

## fig_main_returns

Files: `fig_main_returns.png`, `fig_main_returns.pdf`, `fig_main_returns_nocap.png`, `fig_main_returns_nocap.pdf`

Dots: one training seed (mean over 50 parameter sets x 2 deterministic episodes). Black: mean over seeds with t 95% interval. Axes are matplotlib defaults (not truncated for emphasis).

## fig_probe

Files: `fig_probe.png`, `fig_probe.pdf`, `fig_probe_nocap.png`, `fig_probe_nocap.pdf`

Ridge probes, 5-fold CV over parameter sets; bars = mean over seeds, error bars = t 95% interval over seeds. Negative R² = worse than predicting the mean. Random encoder and raw history (History-MLP rollouts) are taken from the main History-MLP runs.

## fig_ablation

Files: `fig_ablation.png`, `fig_ablation.pdf`, `fig_ablation_nocap.png`, `fig_ablation_nocap.pdf`

Points: mean over seeds of the paired return difference, with a paired t 95% interval over seeds. normal − zero: history and mask set to zero; normal − shuffled: history from a shadow episode on a different parameter set. Same 50 parameter sets and episode seeds as the main evaluation.

## fig_phase3

Files: `fig_phase3.png`, `fig_phase3.pdf`, `fig_phase3_nocap.png`, `fig_phase3_nocap.pdf`

Values from the Phase 3 per-seed tables (mean over seeds, t 95% interval over seeds). Mid-episode panels use only episodes alive at T0 and compare each episode with its no-change control; methods that often fall before T0 contribute few episodes (see n_eps_reached_T0 / n_seeds_with_data in phase3_plotted.csv). Multiple comparisons: the Phase 3 summary reports 468 unadjusted pairwise intervals; individual differences should be treated as exploratory.

