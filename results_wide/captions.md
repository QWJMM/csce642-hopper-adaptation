# Figure captions

Captions of every figure in results_wide/. Each figure exists twice: `<name>.png/.pdf` with the caption embedded below the axes, and `<name>_nocap.png/.pdf` without it (for LaTeX, where the caption goes into \caption{...}). The text below is identical to the embedded caption.

## fig_learning_curves

Files: `fig_learning_curves.png`, `fig_learning_curves.pdf`, `fig_learning_curves_nocap.png`, `fig_learning_curves_nocap.pdf`

Training returns of the stochastic (sampled-action) policy on randomized dynamics, from progress.csv; these are NOT the deterministic evaluation returns of the main table. Each seed is averaged within 20k-step bins on a common grid; line = mean over seeds, band = t 95% interval over seeds. RMA: the solid curve is phase 1, trained with the TRUE z = mu(e) (privileged), so it is not directly comparable to the other methods; the dotted vertical line marks the end of phase 1 (from config). RMA phase 2 has no training-return record in progress.csv; its separate log (progress_phase2.csv) records returns of the frozen policy acting with DETERMINISTIC mean actions and z_hat (dashed), a different quantity.

## fig_kl_trigger

Files: `fig_kl_trigger.png`, `fig_kl_trigger.pdf`, `fig_kl_trigger_nocap.png`, `fig_kl_trigger_nocap.pdf`

Share of PPO iterations that stopped before update_epochs = 10 because approx_kl exceeded target_kl = 0.02, read directly from the logged epochs_done (no inference). Each seed is averaged within 100k-step bins; line = mean over seeds, band = t 95% interval over seeds. RMA: phase 1 only (PPO with the true z); phase 2 is not a PPO update. Whole-run and per-phase values, the approx_kl > target_kl proxy and Welch comparisons are in kl_early_stop.md. All runs use a linearly annealed learning rate (anneal_lr: true; logged rate 3.0e-04 at the first iteration and 3.1e-07 at the last of a 2M-step run), so the decline of the curves towards the end of training coincides with the shrinking update size and should not be read as a change in the methods' behaviour alone.

## fig_main_returns

Files: `fig_main_returns.png`, `fig_main_returns.pdf`, `fig_main_returns_nocap.png`, `fig_main_returns_nocap.pdf`

Dots: one training seed (mean over 50 parameter sets x 2 deterministic episodes). Black: mean over seeds with t 95% interval. Axes are matplotlib defaults (not truncated for emphasis).

## fig_narrow_vs_wide

Files: `fig_narrow_vs_wide.png`, `fig_narrow_vs_wide.pdf`, `fig_narrow_vs_wide_nocap.png`, `fig_narrow_vs_wide_nocap.pdf`

Open markers: default range (results_replication/); filled: wide range (this build). (a) seed-level mean return with t 95% interval over seeds; (b) seed-level difference to DR (DR − Nominal for the first entry) with Welch t 95% interval. Each setting is evaluated on its own 50 parameter sets drawn from its own training range, and the seed counts differ, so absolute returns in (a) are on different evaluation sets; differences in (b) compare methods within one setting. Values: narrow_vs_wide_plotted.csv.

