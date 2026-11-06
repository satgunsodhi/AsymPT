# v2 results (clean retrain with mirror flips; superseded by v3)

Files written by `AsymPT_Workflow.ipynb` on Kaggle (T4, commit `1b051dc`, 2026-11-03), kept as the run produced them;
`asympt-clean-retrain_final.log` is the run's full output.

* **Native numbers use the old upsampling** (`scipy.ndimage.zoom(order=0)`, about one native pixel off the dataset's
  224² grid), so v2's native Dice is underestimated; compare v2 with later runs at 224².
* `rebuilt_results_224.csv` / `rebuilt_results_native.csv` were rebuilt from the per-case CSVs before the run's own
  tables were saved: rows 1-6 with per-organ Dice added. Their Dice and HD95 equal `retrain_results_table*.csv`.
* **`retrain_margins.csv` uses an unsourced baseline:** Swin UNETR at 80.20 Dice (margin −1.92). The sourced value is
  83.48 (Swin UNETR as retrained by UNETR++), a margin of −5.20.
