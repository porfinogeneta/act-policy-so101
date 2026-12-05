#!/usr/bin/env python3
"""Locate the pen on the table in the robot base frame using BOTH cameras.

Rules:
  * a camera that finds no pen, or whose result falls outside its calibrated
    region (+ margin), is ignored;
  * if both cameras give a result, the XY (and angle) are averaged;
  * if only one does, that one is used;
  * if neither does, status = none.

Each run appends a row to the CSV (default coverage.csv) and redraws the cumulative
plot (default coverage.png) with every row so far.

Usage:
    python locate_pen.py --live                         # grab both cameras now
    python locate_pen.py --left img_l.jpg --right img_r.jpg
Camera indices for --live are the macOS indices *right now*: they can change after a
replug (check with find_cameras.py).
Angle: 0 deg = pen pointing straight away from the base, CCW from above, -90..+90.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_marker import annotate, base_angle, detect_pen, to_table  # noqa: E402

MARGIN_CM = 5.0   # tolerance outside the calibration points' bounding box
FIELDS = ["time", "status", "x_cm", "y_cm", "angle_deg", "dir_deg",
          "left_x", "left_y", "left_angle", "left_dir", "right_x", "right_y", "right_angle", "right_dir",
          "gap_cm", "note"]


def grab(index, w, h):
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        sys.exit(f"cannot open camera index {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    frame = None
    for _ in range(25):
        ok, f = cap.read()
        if ok:
            frame = f
    cap.release()
    if frame is None:
        sys.exit(f"camera {index} returned no frames")
    return frame


def measure(img, calib, cam):
    """Return (dict(x, y, angle) or None, note)."""
    if calib.get("width") and img.shape[1] != calib["width"]:
        return None, f"{cam}: image is {img.shape[1]} px wide, calibrated at {calib['width']}"
    c = calib.get(cam)
    if not c:
        return None, f"{cam}: no calibration"
    det = detect_pen(img)
    if det is None:
        return None, f"{cam}: no pen found"
    H = np.array(c["H"], dtype=float)
    x, y = to_table(H, det["center_px"])
    ang = base_angle(H, det)
    if "region_cm" in c:
        x0, x1, y0, y1 = c["region_cm"]
        if not (x0 - MARGIN_CM <= x <= x1 + MARGIN_CM and y0 - MARGIN_CM <= y <= y1 + MARGIN_CM):
            return None, f"{cam}: detection at ({x:.0f},{y:.0f}) cm is outside its calibrated region"
    note = f"{cam}: one end hidden" if det["occluded"] else ""
    fx, fy = to_table(H, det["far_end_px"])
    cx, cy = to_table(H, det["cap_end_px"])
    direction = math.degrees(math.atan2(cy - fy, cx - fx))   # far end -> cap end, -180..180
    return {"x": x, "y": y, "angle": ang, "dir": direction, "det": det}, note


def mean_angle(a, b):
    """Average of two undirected-line angles (period 180 deg)."""
    s = math.sin(math.radians(2 * a)) + math.sin(math.radians(2 * b))
    c = math.cos(math.radians(2 * a)) + math.cos(math.radians(2 * b))
    return math.degrees(math.atan2(s, c)) / 2.0


def mean_dir(a, b):
    """Average of two directed angles (period 360 deg)."""
    s = math.sin(math.radians(a)) + math.sin(math.radians(b))
    c = math.cos(math.radians(a)) + math.cos(math.radians(b))
    return math.degrees(math.atan2(s, c))


def combine(left, right):
    if left and right:
        gap = math.hypot(left["x"] - right["x"], left["y"] - right["y"])
        return ("both", (left["x"] + right["x"]) / 2, (left["y"] + right["y"]) / 2,
                mean_angle(left["angle"], right["angle"]), mean_dir(left["dir"], right["dir"]), gap)
    one = left or right
    if one:
        return ("left_only" if left else "right_only", one["x"], one["y"], one["angle"], one["dir"], None)
    return ("none", None, None, None, None, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--left"), ap.add_argument("--right")
    ap.add_argument("--left-index", type=int, default=0)
    ap.add_argument("--right-index", type=int, default=2)
    ap.add_argument("--calib", default=str(Path(__file__).resolve().parent / "calib.json"))
    ap.add_argument("--csv", default=str(Path(__file__).resolve().parent / "output" / "coverage.csv"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "output" / "marker_detections"))
    ap.add_argument("--no-save", action="store_true", help="do not append to the CSV")
    ap.add_argument("--plot", default=str(Path(__file__).resolve().parent / "output" / "coverage.png"), help="cumulative coverage plot, redrawn after every reading")
    ap.add_argument("--no-plot", action="store_true", help="do not redraw the plot")
    args = ap.parse_args()

    calib = json.load(open(args.calib))
    w, h = calib.get("width") or 640, calib.get("height") or 480
    if args.live:
        imgs = {"cam_left": grab(args.left_index, w, h), "cam_right": grab(args.right_index, w, h)}
    elif args.left and args.right:
        imgs = {"cam_left": cv2.imread(args.left), "cam_right": cv2.imread(args.right)}
        if any(v is None for v in imgs.values()):
            sys.exit("cannot read one of the images")
    else:
        sys.exit("give --live, or both --left and --right")

    res, notes = {}, []
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for cam, img in imgs.items():
        r, note = measure(img, calib, cam)
        res[cam] = r
        if note:
            notes.append(note)
        cv2.imwrite(str(out_dir / f"{stamp}_{cam}_raw.jpg"), img)   # untouched frame, for replaying detections
        cv2.imwrite(str(out_dir / f"{stamp}_{cam}.jpg"), annotate(img, r["det"] if r else None))

    status, x, y, ang, dirn, gap = combine(res["cam_left"], res["cam_right"])
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "status": status,
           "x_cm": x, "y_cm": y, "angle_deg": ang, "dir_deg": dirn, "gap_cm": gap, "note": "; ".join(notes)}
    for cam, pre in (("cam_left", "left"), ("cam_right", "right")):
        r = res[cam]
        row[f"{pre}_x"], row[f"{pre}_y"], row[f"{pre}_angle"], row[f"{pre}_dir"] = (
            (r["x"], r["y"], r["angle"], r["dir"]) if r else (None, None, None, None))
    row = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}

    if status == "none":
        print("status: none  (pen not found by either camera)")
    else:
        print(f"status: {status}   x={row['x_cm']} cm  y={row['y_cm']} cm  angle={row['angle_deg']} deg, points toward cap at {row['dir_deg']} deg"
              + (f"   (cameras differ by {row['gap_cm']} cm)" if gap is not None else ""))
    for n in notes:
        print("  note:", n)
    print(f"annotated images: {out_dir}/{stamp}_cam_*.jpg")

    if not args.no_save:
        path = Path(args.csv)
        old = []
        if path.exists():
            with open(path, newline="") as f:
                old = list(csv.DictReader(f))      # older files may lack the new columns
        with open(path, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=FIELDS, restval="")
            wr.writeheader()
            wr.writerows(old + [row])
        print(f"appended to {path}")
        if not args.no_plot:
            import plot_coverage   # redraw the plot with ALL rows, including this one
            plot_coverage.main([str(path), "--out", args.plot])


if __name__ == "__main__":
    main()
