# ACT pick-and-place on a low-cost robot arm: how far does it generalize?

Imitation-learning project on the SO101 arm (Hugging Face LeRobot, ACT policy): pick a marker and drop it in a box.
The question was not "does it work", but **where it stops working**, so I held out parts of the workspace and measured.

**Write-up:** [ACT Training: How I Achieved a 0% and a 85% Success Rate](https://porfinogeneta.substack.com/p/act-training-how-i-achieved-a-0-and?r=7apjic)
· **Dataset:** [szymmon/pick_marker_20261124_175335](https://huggingface.co/datasets/szymmon/pick_marker_20261124_175335)
· **Model:** [szymmon/act_so101_marker_held_out](https://huggingface.co/szymmon/act_so101_marker_held_out)

## Result

| Evaluation set | Successes | Success rate |
|---|---|---|
| In-distribution | 28 / 30 | 93.3% |
| Orange: held-out middle of the workspace (interpolation) | 17 / 20 | 85.0% |
| Purple: held-out left edge (out of distribution) | 0 / 10 | 0.0% |

![success table](eval/results/success_table.png)

The policy interpolates to unseen positions but does not extrapolate past the edge of the data.
Caveat: the interpolation rate is probably inflated (the marker is long and reaches into covered regions, and it
sometimes rolled into a known position when touched), see the write-up.

![demo: episodes 3, 16, 25 at 2x speed](eval/results/demo/demo_ep3_16_25_2x.gif)

*Rollouts of episodes 3, 16 and 25 (left and right camera), 2x speed. Full-quality video: [`demo_ep3_16_25_2x.mp4`](eval/results/demo/demo_ep3_16_25_2x.mp4).*

Demo clips (2x speed, one per case) are in [`eval/results/rollouts_selected/`](eval/results/rollouts_selected/):
success in-distribution (`ep06`), success interpolation (`ep34`), fail in-distribution (`ep50`), fail out-of-distribution (`ep23`).

## What I did (Google XYZ)

- **Trained an ACT policy that grasps and places a marker at 93% in-distribution and 85% on unseen interpolation positions**,
  measured over 60 real-robot trials, by recording 98 teleoperated episodes (3 cameras, 30 fps), holding out 43 of them
  and training on the other 55 (one RTX 4090, about 2 h, about $2 of compute, tracked in Weights & Biases).
- **Made the generalization test fair and reproducible**, measured by a fixed set of 60 evaluation positions
  (30 in-distribution, 20 interpolation, 10 out-of-distribution) used for every model, by requiring every test point to lie outside
  a 3x3 cm square around any training grasp and checking reachability with IK/FK before the robot moves.
- **Quantified dataset coverage without extra hardware**, measured as a map of grasp positions for all 98 episodes
  (with automatic outlier flags), by detecting the grasp frame from the gripper-vs-command gap, running forward kinematics
  for XY, and fitting a camera-to-table homography to read the marker's angle.
- **Automated the real-robot evaluation loop**, measured by one command per trial, by driving the arm to each point with IK,
  confirming the pose with FK, then running the policy while logging the grasp position and the distance to the nearest training grasp.

## Dataset and split

| Training coverage map (grasp positions, forward kinematics) | Train / held-out split |
|---|---|
| ![coverage](eval/data/all_points.png) | ![split](eval/data/split.png) |

## Evaluation set

Green = legal in-distribution cells, orange and purple = held-out regions, grey = rejected by the 3x3 cm rule,
blue dots = training grasps, numbered circles = the 60 evaluation points (0.5 cm grid).

![evaluation points](eval/results/legal_regions_3x3.png)

## What I would do differently

- Make the demonstrations more consistent (same grasp point, open the gripper later and less wide so it does not scoop the marker).
- Use an object without a long axis (a cube) so rolling and overlap between regions do not blur the result.
- Tie the 3x3 cm exclusion rule to the object size instead of a fixed number.
- Add a top-down camera instead of the homography for marker position and angle.
- Next: retrain on all data, then try VLA models.

## Repo map

```
helpers/   camera calibration (homography), marker detection, read-only FK of the arm
eval/      dataset coverage, train/held-out split, evaluation point sampling, trial runner, results
docs/      METHOD.md: detailed method notes (grasp detection, homography, outlier rules, evaluation plan)
commands.md  LeRobot record / train / rollout commands
```

Details of every evaluation script: [`eval/README.md`](eval/README.md). Tests: `pytest` from the repo root.
Python environment: LeRobot (`lerobot` conda env). Real-robot scripts move the arm; read their docstrings and use `--dry-run` first.
