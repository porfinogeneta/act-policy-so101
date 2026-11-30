# Probe script: finding test positions for the held-out ACT evaluation (design)

Status: draft for approval. Nothing is built yet.

## Intent
The held-out policy (`act_so101_marker_held_out`) is trained on the train split. Before evaluating it, we need
to know where the test positions are: the two held-out regions on the coverage map, and fresh in-distribution
positions. Cameras can't give absolute positions (homography is approximate and the left camera moved), so the
end effector is the ruler: the user holds the gripper where the marker would be gripped and a live script
reports where that is relative to the regions and to the training data.

## What we are testing (from split_plot.py)
- Purple: held-out left edge, sideways -20..-14 cm, forward 5..50 cm. Extrapolation test.
- Orange: held-out middle hole, sideways -4..4 cm, forward 22..34 cm. Interpolation test.
- In-distribution: fresh positions inside the training region.
Frame: forward = x_cm, sideways s = -y_cm, cm, robot base origin.

## Goals
1. See, live, where the gripper is relative to the purple and orange regions, and when it is on a boundary.
2. Show each region's boundary live (distance to the edge, ON BOUNDARY) so it can be marked with tape.
3. Record valid test positions (purple, orange and in-distribution) with their joint pose, so a position can be
   revisited, and photos of the marker placed there from both cameras.
4. Reuse the existing code: read-only FK from `gripper_position.py`, training positions from
   `dataset_coverage.csv` minus `held_out_episodes.json`.

## Non-goals (decided to keep it simple)
- No marker-footprint or segment overlap test, no image-retrieval test, no grip-offset statistics.
- No marker angle in the validity rule. Position only.
- No camera drift correction.
- Arm replay is not built now. Joint poses are saved so it can be added later.

## Anti-goals
- A position counted as valid that coincides with a training episode.
- Anything that moves the arm or changes torque. The script only reads.

## Approaches considered
1. Marker-footprint overlap in table coordinates: precise, but needs the grip offset along the marker, which
   we can only estimate noisily (cameras disagree, SD 1.5 vs 2.4 cm). Rejected for now.
2. Image-space retrieval of the nearest training photo: closest to what the policy sees, but needs alignment
   for camera drift. Rejected for now.
3. **Chosen: position-only rule on grip points.** One number to defend, nothing depends on the cameras.
   Its weakness is that a 13 cm marker can overlap training markers even when the grip points are far apart.
   This is accepted, and orange is therefore not a clean out-of-distribution test.

## Decisions
- **Training positions**: grip XY from `dataset_coverage.csv`, rows with a grip position (status `grip`
  or `suspect`; `none` has no position), episodes not in `held_out_episodes.json` (54 points).
- **Square size**: 3 x 3 cm, approved. Purple strip is taken as forward 5..50 cm (as drawn in split.png).
- **Validity rule** (all three modes): no training grip inside the 3 x 3 cm square centred on the
  probe (Chebyshev distance > 1.5 cm to every training grip). The 3 x 3 size is a chosen parameter, about one
  SD of the noisy grip-offset estimate, not a derived value. It is a constant at the top of the script.
- **Orange**: probe must be inside the orange box and pass the 3 x 3 rule.
- **In-distribution**: probe must pass the 3 x 3 rule and lie inside the convex hull of the training grips,
  outside the orange box (my call, so it is truly inside the training region).
- **Purple**: probe must be inside the purple strip and pass the 3 x 3 rule. The boundary is shown live
  as for orange.
- **Live display** (terminal, about 5 Hz): x, y, region, signed distance in cm to the nearest boundary edge,
  distance to the nearest training grip, and a flag ON BOUNDARY when within 0.5 cm of an edge (my call).
- **No modes**: `probe.py` probes in-distribution positions only. Purple and orange are out of distribution by
  construction, so nothing is recorded for them; their boundaries are only shown in the live readout and marked with tape. (Changed after review: earlier drafts had purple/orange probe modes.)
- **Keys**: `s` saves the probe (appends to `probes.json`: mode, joints, x, y, nearest-train distance,
  region, timestamp). `p` saves the two camera photos for the last probe, after the marker is placed.

- **Cameras**: referenced by name (`cam_left`, `cam_right`), indices as constants. The record command used
  0/2 and the rollout command 2/1, so confirm the mapping with `find_cameras.py` before the session.

## Known limits
- FK absolute offset is a few cm; spacing between points is more reliable than absolute position.
- The 13 cm marker is longer than the 12 cm hole, and training markers around it extend into it, so orange
  cannot be a clean out-of-distribution test. Report orange results as interpolation.
- Marker rotation is not part of the rule.

## Left to the builder
File layout, terminal rendering, key handling, camera capture details, naming of saved photos.
