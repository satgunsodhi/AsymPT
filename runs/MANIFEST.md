# Run records

## `AsymPT_Orientation_Resolution.ipynb` (v4, 336²)

The final experiments ran on free notebook GPUs, which end a session after at most 12 h. The notebook resumes
from its last checkpoint on Google Drive (saved every 5 epochs), so the run spans several sessions. `sessions/`
holds the executed notebook of every session, unmodified (renamed only; SHA-1 below), in the order they ran.

Stages: O1 = `dev3s_upright` (15 scans, 3 held out), O2 = `final18_upright` (v4, 224²), R = `final18_r336`
(336² input). The promotion decision (O1 against v3 on the held-out scans) is in
`outputs/orientation_resolution/orientation_choice.json`.

| File | Contents | SHA-1 |
|---|---|---|
| `sessions/S01_2026-11-04_O1-e001-031.ipynb` | O1 epochs 1-31 | `ff1be25486fa` |
| `sessions/S02_2026-11-05_O1-e031-150_O2-e001-044.ipynb` | O1 resumed at 30: epochs 31-150; promotion decision (+1.50, promoted); O2 epochs 1-44 | `4abe36b5b51b` |
| `sessions/S03_2026-11-05_O2-e046-116.ipynb` | O2 resumed at 45: epochs 46-116 | `629f82367c1c` |
| `sessions/S04_2026-11-05_O2-e126-150_R-e001-010.ipynb` | O2 resumed at 125: epochs 126-150 (complete); R epochs 1-10 | `f45d2f8243f3` |
| `sessions/S05_2026-11-05_R-e011-020.ipynb` | R resumed at 10: epochs 11-20 | `6d4c73f0465c` |
| `sessions/S06_2026-11-05_R-e021-113.ipynb` | R resumed at 20: epochs 21-113 | `e64e6ab6a952` |
| `sessions/S07_2026-11-06_R-e111-141.ipynb` | R resumed at 110: epochs 111-141 | `323ddde7d4ae` |
| `sessions/S08_2026-11-06_R-e141-150.ipynb` | R resumed at 140: epochs 141-150 (complete); the test scoring it then started was cut off by the session end | `21cb43bcc99f` |
| `sessions/S09_2026-11-06_scoring.ipynb` | Kaggle, CPU: all stages complete; v3 re-scored (81.41 / 82.04, as reported); test scoring and results CSVs (sections 7-8) | `2b1945e0cd90` |

Epochs after the last save of a session ran again in the next one (e.g. 111-113); the per-epoch logs in
`outputs/orientation_resolution/*_log.csv` keep the run that the final weights come from.

Gaps: O2 epoch 45 and epochs 117-125 ran after the last autosave of S02 and S03, so no notebook shows them;
their values are in `final18_upright_log.csv`.

Earlier autosaves, duplicate downloads and sessions that trained nothing are not included.

### Stitched record

`AsymPT_Orientation_Resolution_executed.ipynb` is all sessions in one notebook (code of the last session; under
each cell, the outputs of every session in order; secret-like strings scrubbed). Sessions 1-8 ran on Colab and
session 9 on Kaggle, so a few setup cells differ; their headers say so, and the outputs of the Colab-only data
download cell are left out. Rebuild it with:

```
python -I runs/stitch_sessions.py runs/AsymPT_Orientation_Resolution_executed.ipynb runs/sessions/S0*.ipynb \
  --note "O2 epoch 45 and epochs 117-125 ran after the last autosave of sessions 2 and 3; their per-epoch values are in final18_upright_log.csv."
```

## `AsymPT_Workflow.ipynb` (v3)

`AsymPT_Workflow_v3_executed.ipynb` is the executed notebook of the v3 run, downloaded from Kaggle unmodified
(renamed only; SHA-1 `659d1ef3a5f5`): one 10.17 h session on a T4, 2026-11-03/04, `asympt` at `38db91e` (printed in
its first output). Its full text output is also in `outputs/retrain_run_v3/asympt-clean-retrain.log`.

`AsymPT_Workflow.ipynb` in the repository root is this notebook's code with three edits made after the run:

| Cell | As run | In the repository |
|---|---|---|
| Introduction | "v3 (this run)" | "v3 (the reported run)", plus a paragraph with the result |
| Package install | `asympt.git` (main, which was `38db91e`) | pinned: `asympt.git@38db91e…` |
| Baseline margins | U-Net, TransUNet, Swin-Unet, Swin UNETR **80.20** (unsourced) | adds UNETR and MISSFormer; Swin UNETR **83.48** (UNETR++) |

Only the last changes an output, `retrain_margins.csv`; see `outputs/retrain_run_v3/README.md`.
