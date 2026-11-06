# v3 results (clean retrain, no mirror flips)

Files written by `AsymPT_Workflow.ipynb` on Kaggle (T4, `asympt` at `38db91e`, 2026-11-04), kept as the run produced
them. The executed notebook is `runs/AsymPT_Workflow_v3_executed.ipynb`; `asympt-clean-retrain.log` is its full output.

**`retrain_margins.csv` uses an unsourced baseline.** The run compared against Swin UNETR at 80.20 Dice, a value that
appears in no reference (margin +1.21). The sourced value is 83.48 (Swin UNETR as retrained by UNETR++), giving a
margin of −2.07. The run also left out UNETR and MISSFormer. The corrected v3 margins, against all six baselines, are
in `outputs/orientation_resolution/margins.csv` (rows `v3`), where v3 was re-scored with the same result (81.41).
The other files are unaffected.
