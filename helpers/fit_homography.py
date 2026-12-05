#!/usr/bin/env python3
"""Fit a pixel -> table (x, y in base frame, cm) homography per camera from the
points collected by calibrate_cameras.py, and report how good the fit is.

    python fit_homography.py [calib_points.json] [--out calib.json]

The output calib.json is what detect_marker.py reads (--calib calib.json --cam cam_right).
Valid only at the camera resolution used during calibration, and only for objects on
the plane the points were taken on (the table).
"""
import argparse
from pathlib import Path
import json
import sys

import cv2
import numpy as np


def fit(uv, xy):
    H, _ = cv2.findHomography(uv, xy, method=0)   # plain least squares
    if H is None:
        raise ValueError("homography fit failed (degenerate points?)")
    proj = cv2.perspectiveTransform(uv.reshape(-1, 1, 2), H).reshape(-1, 2)
    return H, np.linalg.norm(proj - xy, axis=1)


def loo_errors(uv, xy):
    """Leave-one-out error: honest estimate of accuracy on a NEW position."""
    errs = []
    for i in range(len(uv)):
        keep = np.arange(len(uv)) != i
        H, _ = cv2.findHomography(uv[keep], xy[keep], method=0)
        if H is None:
            errs.append(np.nan)
            continue
        p = cv2.perspectiveTransform(uv[i].reshape(1, 1, 2), H).reshape(2)
        errs.append(float(np.linalg.norm(p - xy[i])))
    return np.array(errs)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("points", nargs="?", default=str(Path(__file__).resolve().parent / "calib_points.json"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "calib.json"))
    args = ap.parse_args()

    data = json.load(open(args.points))
    pts = data["points"]
    if len(pts) < 4:
        sys.exit(f"need at least 4 points, have {len(pts)} (8-10 recommended)")
    allxyz = np.array([p["xyz_cm"] for p in pts], dtype=np.float64)
    z = allxyz[:, 2]
    print(f"{len(pts)} poses, table height z = {z.mean():.2f} cm "
          f"(spread {z.max() - z.min():.2f} cm)")
    if z.max() - z.min() > 1.0:
        print("WARNING: z varies by more than 1 cm: some points were not on the table. "
              "The homography assumes one flat plane; redo or remove the outliers.")

    result = {"width": data.get("width"), "height": data.get("height"),
              "plane_z_cm": float(z.mean())}
    for cam in ("cam_left", "cam_right"):
        # only the poses where this camera saw the tip
        sel = [p for p in pts if p.get(cam) is not None]
        if len(sel) < 4:
            print(f"\n{cam}: only {len(sel)} usable points (need >= 4, 8+ recommended): skipped")
            continue
        xy = np.array([p["xyz_cm"][:2] for p in sel], dtype=np.float64)
        sv = np.linalg.svd(xy - xy.mean(0), compute_uv=False)
        if sv[1] < 0.15 * sv[0]:
            print(f"WARNING ({cam}): the points lie almost on a line; spread them out.")
        print(f"\n{cam}: using {len(sel)} of {len(pts)} poses; covers "
              f"x {xy[:,0].min():.0f}..{xy[:,0].max():.0f} cm, y {xy[:,1].min():.0f}..{xy[:,1].max():.0f} cm "
              "(do not trust positions outside this region)")
        uv = np.array([p[cam] for p in sel], dtype=np.float64)
        H, err = fit(uv, xy)
        loo = loo_errors(uv, xy) if len(sel) >= 6 else None
        print(f"{cam}: fit error mean {err.mean():.2f} cm, max {err.max():.2f} cm")
        if loo is not None:
            print(f"{cam}: leave-one-out error mean {np.nanmean(loo):.2f} cm, "
                  f"max {np.nanmax(loo):.2f} cm   <- expected error on new positions")
        for i, e in enumerate(err):
            print(f"   point {i + 1}: xy=({xy[i, 0]:.1f}, {xy[i, 1]:.1f}) cm  err {e:.2f} cm")
        result[cam] = {"H": H.tolist(), "n_points": len(sel),
                       "mean_err_cm": float(err.mean()),
                       # bounding box of the calibration points: detections far
                       # outside it are not trusted by locate_pen.py
                       "region_cm": [float(xy[:, 0].min()), float(xy[:, 0].max()),
                                     float(xy[:, 1].min()), float(xy[:, 1].max())]}
    json.dump(result, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
