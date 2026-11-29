# results_kl_variants/ -- History-MLP KL-stopping variants (training return)

Source of the report appendix sentence on History-MLP variants with relaxed or disabled KL early
stopping. Default range (gains [0.3, 1.3], mass [0.7, 1.3], friction [0.5, 1.5]), 2M steps.

These files come from an earlier build of `scripts/report/make_report_assets.py` on the first
machine used for the project. The run directories of the variants (`runs/hmlp_enclr`,
`runs/hmlp_kl005`, `runs/hmlp_nokl`, 5 seeds each) and of the 10-seed baselines in these files are
**not part of this repository**, so the files cannot be regenerated from it. The variants were not
run in the 20-seed replication (`results_replication/`) or in the wide range (`results_wide/`).

| File | Content |
|---|---|
| `auc.csv` | area under the stochastic training-return curve per method, cut-offs 1M and 2M steps; mean and t 95% interval over seeds; `mean_return_over_window` = AUC / cut-off |
| `learning_curves.csv` | binned training-return curves (20k-step bins), mean and t 95% interval over seeds |
| `kl_early_stop_summary.csv` | per seed: share of PPO iterations stopped early (`early_stop_exact`, only where `epochs_done` was logged), a KL-trigger proxy, and mean epochs, overall and per 0.5M-step block |

Methods: `history_mlp` (target_kl = 0.02, the setting used everywhere else), `hmlp_kl005`
(target_kl = 0.05), `hmlp_nokl` (no target_kl), `hmlp_enclr` (target_kl = 0.02, encoder learning
rate 1e-4), plus `dr`, `oracle`, `hmlp_frozen` and `rma` for reference.

Mean training return over the full 2M steps (`auc.csv`, cut-off 2M): History-MLP 661.3
(10 seeds), target_kl 0.05: 606.2, no target_kl: 473.0, encoder LR 1e-4: 644.9 (5 seeds each).
These are training returns of the stochastic policy, not evaluation returns.
