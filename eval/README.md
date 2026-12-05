# Evaluation of the held-out ACT policy

Plan and rationale: the "Evaluation plan" in `../README.md`.

Run everything with `~/anaconda3/envs/lerobot/bin/python`. Frame: forward `f = x_cm`, sideways `s = -y_cm`, cm,
base at the origin. Tests: `pytest` from the repo root.

| step | script | reads | writes |
|---|---|---|---|
| 1. where the pen was in each episode | `dataset_coverage.py <repo_id>` | dataset, `../helpers/calib.json` | `data/dataset_coverage.csv/png`, `data/dataset_first_frames/`, `data/overlay_*.jpg` (only the images used in the article are kept in the repo) |
| 2. train / held-out split map | `split_plot.py` | `data/dataset_coverage.csv` | `data/split.png` (the purple and orange regions are `REGIONS` in `probe_logic.py`) |
| 3. train the held-out policy | see `../commands.md` | `data/held_out_episodes.json` | |
| 4. random positions, IK/FK-checked: in-distribution (30; ids 6, 15, 23 re-picked by hand in empty spots after the suspect ep. 21 made the old ones illegal) or a held-out region (orange 20, purple 10, `--region orange|purple`; purple is mostly unreachable, only ~127 of 1161 legal cells pass IK/FK) | `sample_eval_points.py [--region indist\|orange\|purple] [--n N]` | `data/*`, dataset | `results/eval_points[_orange\|_purple].json`, `results/eval_points.png` (not kept) |
| 5. drive the arm there (gripper closed, no marker) and confirm with FK | `go_to_points.py [--dry-run]` | `results/eval_points.json` | `results/eval_run.json` |
| 6. one trial: go to a point, you place the marker, run the policy (recorded + uploaded, grip logged) | `run_trial.py --point N [--set indist\|orange\|purple] [--policy ...]` | `results/eval_points[_orange\|_purple].json` | `results/rollout_log.json`, `results/rollout_logs/`, Hub dataset |

`probe_logic.py` holds the legality rule (no training grip inside the 3x3 cm square, inside the training
hull, outside purple and orange) and the region geometry; the other scripts import it.
`go_to_points.py` moves the arm: read its docstring first, start with `--dry-run`.

The manual probing (`probe.py`, `probes.json`, photos, design docs) was removed; `probe_logic.py` stays because
the eval point sampling and the plots use it.
