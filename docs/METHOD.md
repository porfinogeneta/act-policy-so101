# Method notes: pen start-position coverage and evaluation plan (technical details)

Goal: check that the recorded episodes cover the workspace, i.e. where the pen was
(x, y in the robot base frame) and how it was rotated, one point per episode.

Base frame: +X forward, +Y left, +Z up, units cm, origin at the robot base.
Plot frame: forward = up, sideways = -Y, so the robot's left is negative and its right positive.

## Repo layout

```
helpers/   reusable tools, no evaluation logic
  calibrate_cameras.py, fit_homography.py, calib.json, calib_points.json   camera -> table homography
  detect_marker.py, locate_pen.py, plot_coverage.py, overlay.py             pen detection, live reading, plots
  find_cameras.py, gripper_position.py                                     camera probing, read-only FK
  output/    generated: camera_photos/, marker_detections/, coverage.csv/png, latest.png
  tests/
eval/      everything for evaluating the held-out policy (see eval/README.md)
  dataset_coverage.py, split_plot.py, probe_logic.py, sample_eval_points.py, go_to_points.py
  data/ (coverage CSV, held_out_episodes.json, first frames, overlays)  results/  tests/  docs/
commands.md   lerobot record / train / rollout commands
conftest.py   lets pytest import helpers/ and eval/ (run `pytest` from here)
```
`eval/` imports from `helpers/`, never the other way round. All default paths are relative to the script,
so every script can be run from any directory.

## Final method (eval/dataset_coverage.py)

Position and rotation come from different sources.

### Position: where the gripper closed on the pen
1. Load the LeRobot dataset (`LeRobotDataset(repo_id)`), `action` and `observation.state` per episode.
2. **Grip frame**: the first frame where the follower's gripper reading stays more than
   `GRIP_GAP = 3` units above the commanded gripper action for `GRIP_HOLD = 10` consecutive
   frames. When the jaws close on the pen the command goes to about 1 while the reported
   position stays blocked at about 6.6, so the gap appears at the moment of grasping.
3. **XY**: forward kinematics (placo through `lerobot.model.kinematics.RobotKinematics`,
   URDF `so101_new_calib.urdf`, target `gripper_frame_link`) of the 5 arm joints in
   `observation.state`, median over the 10 frames starting at the grip frame.
4. **Outlier flags** (red in the plot, printed as `!! episode N: OUTLIER, <reasons>` and again
   in a summary at the end of the run, reasons also in the CSV note column). An episode is
   flagged if any of these holds:
   - tip height above `Z_MAX = 2` cm (at grasp time the tip must be near the table);
   - grip in the first `EARLY_FRAC = 20%` of the episode (the arm has barely moved);
   - grip XY more than `CAM_DISAGREE = 8` cm from the camera-based XY of the pen (typical
     agreement is 0-7 cm, so a larger gap means the grip frame or the image detection is wrong);
   - no grip frame at all (status `none`, not plotted).
   Not seeing the pen in either camera only adds a note (rotation is then missing).

### Rotation: from the camera image (homography)
1. First frame of the episode, `cam_left` and `cam_right`, 640x480.
2. `detect_marker.detect_pen`: dark-pixel threshold relative to the image median, cap blob
   (solid, elongated, not touching the border), pen axis from SVD, walk along the axis to find
   both ends, refit the axis from real pen pixels. All pixel sizes scale with width/1920.
3. Pixel to table: per-camera homography (`calib.json`) mapping pixels to table XY. It was
   fitted by `calibrate_cameras.py` + `fit_homography.py` from poses where the gripper tip
   touched the table and its FK position was paired with the clicked tip pixel.
4. Angle: 0 deg = along the base forward axis, counter-clockwise from above, -90..+90
   (undirected). Direction arrow: far end to cap end.
5. If both cameras see the pen the angles are averaged (doubled-angle average for the
   undirected one), if only one does that one is used.

The camera-based XY is still computed and stored in the CSV (`left_x`, `right_x`, ...) for
comparison, but the plotted position is the grip position.

## Earlier method (locate_pen.py, live)
Same detection, but the pen XY also came from the homography (averaged over both cameras).
Used for the first live readings (`helpers/output/coverage.csv`). It was replaced because the calibration
is limited: the FK tip height varied from about -2.8 cm (near the base) to -8.9 cm (far), so
absolute XY can be off by a few cm, and the pen centre sits 0.5-1 cm above the table, which
shifts it between cameras (typical disagreement 1-2 cm).

## Scripts
| file | purpose |
|---|---|
| `helpers/find_cameras.py` | probe camera indices, save test photos |
| `helpers/gripper_position.py` | read-only FK of the follower (`--watch` for live) |
| `helpers/calibrate_cameras.py`, `helpers/fit_homography.py` | build `helpers/calib.json` |
| `helpers/detect_marker.py` | pen detection and annotation |
| `helpers/locate_pen.py` | live reading from both cameras, appends to `helpers/output/coverage.csv` |
| `eval/dataset_coverage.py` | per-episode coverage from a dataset (this method) |
| `helpers/plot_coverage.py` | draws the map from a CSV |
| `helpers/overlay.py` | darkest-pixel overlay of many frames (used by `dataset_coverage.py`) |

Run in the lerobot env:
```
~/anaconda3/envs/lerobot/bin/python eval/dataset_coverage.py szymmon/pick_marker_20261124_175335
```
Outputs, in `eval/data/`: `dataset_coverage.csv`, `dataset_coverage.png`, `dataset_first_frames/`
(annotated first frames), `overlay_*.jpg`.

## Known limits
- FK has a systematic offset (above), so absolute XY may be off by a few cm; spacing between
  points is more reliable.
- The grip point is where the jaws closed, not necessarily the pen centre.
- The rotation is the pen's orientation before the arm moves; the grip angle itself is not used.
- The gap rule can fire at the wrong time (episodes 17, 21, 25, 57 were flagged). A bad grip
  that is low, late and close to the camera estimate would not be caught.
- The homography is valid only at 640x480, on the table plane, inside the calibrated region.
- Rows with status `none` have no grip; they are counted but not plotted.

## Evaluation plan

Success rate on the real robot is the metric (not validation loss). Fix the test positions
before the first test and reuse them for every model, so differences come from the model.
Log each placement with `helpers/locate_pen.py --live` and plot successes/failures on the coverage map.
About 10-20 trials per condition.

1. Hold out two regions: a middle hole (surrounded by training data, proposed sideways
   -4..+4 cm, forward 22..34 cm) and the left edge (proposed sideways -20..-14 cm).
2. Train on all the other episodes.
3. Test in-distribution: fresh positions inside the training region (fixed in advance). This is
   the gate: if it fails, the held-out results mean nothing.
4. Test the held-out positions, middle hole and left edge. The edge will probably fail; that
   shows where coverage has to end. The hole is the informative generalization test.
5. Train on the whole dataset.
6. Retest the same in-distribution positions as in step 3 (direct comparison between models).
7. Retest the former hole and edge positions. They are now in the training data, so success
   should rise; if it does not, coverage is not the problem.

Notes: only step 3 gates the plan (do not make step 5 depend on held-out results). Pen
rotation is mostly within +-30 deg of forward, so test rotated pens separately if that matters.
Before training, check the flagged outlier episodes (87 and 97 have no grip; 17, 21, 25, 57,
90, 95 have a suspicious grip position) in the video before removing them.
