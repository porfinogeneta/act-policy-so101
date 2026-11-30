#!/usr/bin/env python3
"""Pen start position per episode of a LeRobot dataset (first frame of each episode,
both cameras, same fusion rules as locate_pen.py) -> CSV + coverage plot.

    python dataset_coverage.py szymmon/pick_marker_20261124_175335
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import json  # noqa: E402

import plot_coverage  # noqa: E402
from detect_marker import annotate  # noqa: E402
from locate_pen import FIELDS, combine, measure  # noqa: E402


GRIP_GAP = 3.0     # state - action on the gripper [units], i.e. the pen blocks the jaws
GRIP_HOLD = 10     # frames the gap must persist
EARLY_FRAC = 0.2   # grip in the first 20% of the episode is implausible (arm has barely moved)
CAM_DISAGREE = 8.0 # cm: grip XY vs the camera-based XY of the pen; bigger = one of them is wrong
Z_MAX = 2.0        # cm: a real grip has the tip near the table; above this the grip is flagged


def find_grip(act, st):
    """First frame where the follower's gripper stays more open than commanded
    (pen blocking the jaws). Returns the frame index or None."""
    gap = st[:, 5] - act[:, 5] > GRIP_GAP
    run = 0
    for i, g in enumerate(gap):
        run = run + 1 if g else 0
        if run >= GRIP_HOLD:
            return i - GRIP_HOLD + 1
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id")
    ap.add_argument("--calib", default="calib.json")
    ap.add_argument("--csv", default="dataset_coverage.csv")
    ap.add_argument("--out", default="dataset_coverage.png")
    ap.add_argument("--frames-dir", default="dataset_first_frames")
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(args.repo_id)
    calib = json.load(open(args.calib))
    out_dir = Path(args.frames_dir)
    out_dir.mkdir(exist_ok=True)

    from gripper_position import DEFAULT_URDF, gripper_xyz_cm, make_fk
    kin = make_fk(DEFAULT_URDF)
    df = ds.hf_dataset.with_format(None).to_pandas()
    eps = ds.meta.episodes
    rows, outliers = [], []
    comp = {}   # per-camera darkest-pixel composite of all first frames (black pen on white table)
    for e in range(ds.meta.total_episodes):
        d = df[df.episode_index == e]
        act, st = np.stack(d.action.values), np.stack(d["observation.state"].values)
        gi = find_grip(act, st)
        item = ds[int(eps[e]["dataset_from_index"])]
        res, notes = {}, []
        for cam in ("cam_left", "cam_right"):
            t = item[f"observation.images.{cam}"]
            img = cv2.cvtColor((t.permute(1, 2, 0).numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            r, note = measure(img, calib, cam)
            res[cam] = r
            comp[cam] = img.copy() if cam not in comp else np.minimum(comp[cam], img)
            if note:
                notes.append(note)
            cv2.imwrite(str(out_dir / f"ep{e:03d}_{cam}.jpg"), annotate(img, r["det"] if r else None))
        status, x, y, ang, dirn, gap = combine(res["cam_left"], res["cam_right"])
        # position = where the gripper closed on the pen (FK), rotation = from the image
        reasons = []
        if gi is not None:
            xyz = np.median([gripper_xyz_cm(kin, st[k, :5])[0] for k in range(gi, gi + GRIP_HOLD)], axis=0)
            cam_x, cam_y = x, y                      # camera-based estimate (may be None)
            x, y = float(xyz[0]), float(xyz[1])
            notes.append(f"grip at frame {gi}/{len(d)}, z={xyz[2]:.1f} cm")
            if xyz[2] > Z_MAX:
                reasons.append(f"tip {xyz[2]:.1f} cm above the table plane (limit {Z_MAX} cm)")
            if gi < EARLY_FRAC * len(d):
                reasons.append(f"grip at frame {gi}, only {gi / len(d):.0%} into the {len(d)}-frame episode")
            if cam_x is not None:
                dist = float(np.hypot(x - cam_x, y - cam_y))
                notes.append(f"grip vs camera XY: {dist:.1f} cm")
                if dist > CAM_DISAGREE:
                    reasons.append(f"grip XY is {dist:.1f} cm from the camera estimate (limit {CAM_DISAGREE} cm)")
            else:
                notes.append("pen not seen by any camera")
            status = "suspect" if reasons else "grip"
        else:
            x = y = None
            status = "none"
            reasons.append(f"no frame where the gripper reading stayed >{GRIP_GAP} above the command")
        if reasons:
            msg = f"episode {e}: OUTLIER, " + "; ".join(reasons)
            print("!! " + msg)
            outliers.append(msg)
            notes.append("OUTLIER: " + "; ".join(reasons))
        row = {"time": f"episode {e}", "status": status, "x_cm": x, "y_cm": y, "angle_deg": ang,
               "dir_deg": dirn, "gap_cm": gap, "note": "; ".join(notes)}
        for cam, pre in (("cam_left", "left"), ("cam_right", "right")):
            r = res[cam]
            row[f"{pre}_x"], row[f"{pre}_y"], row[f"{pre}_angle"], row[f"{pre}_dir"] = (
                (r["x"], r["y"], r["angle"], r["dir"]) if r else (None, None, None, None))
        rows.append({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()})
        print(f"ep {e:2d}: {status:5s} x={row['x_cm']} y={row['y_cm']} angle={row['angle_deg']} {row['note']}")
    with open(args.csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        wr.writeheader()
        wr.writerows(rows)
    for cam, im in comp.items():
        cv2.putText(im, f"{cam}: {len(rows)} first frames overlaid", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255), 2)
        cv2.imwrite(f"overlay_{cam}.jpg", im)
    if len(comp) == 2:
        cv2.imwrite("overlay_both.jpg", np.hstack([comp["cam_left"], comp["cam_right"]]))
        print("overlay of all first frames -> overlay_cam_left.jpg, overlay_cam_right.jpg, overlay_both.jpg")
    plot_coverage.main([args.csv, "--out", args.out])
    print(f"\n{len(outliers)} outlier episode(s) of {len(rows)}:")
    for m in outliers:
        print("  " + m)


if __name__ == "__main__":
    main()
