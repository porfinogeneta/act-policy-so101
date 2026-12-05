#!/usr/bin/env python3
"""Detect the marker pen in still images: center (middle of its length and width)
and orientation. Saves an annotated copy of every image.

Without calibration the result is in PIXELS (angle measured on screen).
With --calib (a homography pixel -> table XY in the robot base frame) it also
reports X/Y and the angle relative to the base (0 deg = pen pointing straight
away from the base, +X forward, +Y left, counter-clockwise from above,
range -90..+90).

calib.json format (one entry per camera):
    {"cam_right": {"H": [[..],[..],[..]]}}      # maps (u, v, 1) -> (x, y, 1) in cm

Usage:
    python detect_marker.py output/camera_photos/camera_1.jpg output/camera_photos/camera_2.jpg
    python detect_marker.py img.png --calib calib.json --cam cam_right --csv out.csv
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np


def _wrap90(deg):
    """Fold an undirected-line angle into (-90, +90]."""
    deg = (deg + 90.0) % 180.0 - 90.0
    return 90.0 if deg == -90.0 else deg


def detect_pen(img):
    """Return a dict describing the pen, or None if no pen is found.

    Strategy: the pen has a thick, compact black cap. Dark pixels are
    thresholded relative to the image brightness, then a morphological opening
    removes thin structures (wires, pen outline) so the cap separates from the
    arm. The cap's long axis gives the pen direction; we then walk along that
    axis to find the other end of the pen (stopping if the arm covers it).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # All pixel sizes below were tuned at 1920 px wide; scale for other resolutions.
    sc = img.shape[1] / 1920.0
    px = lambda v: max(int(round(v * sc)), 1)
    thr = 0.45 * float(np.median(gray))
    dark = (gray < thr).astype(np.uint8)
    opened = cv2.morphologyEx(dark, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px(25), px(25))))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
    h_img, w_img = gray.shape
    arm = np.zeros_like(dark)
    cap = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area > 0.02 * h_img * w_img:   # arm: >2% of the frame (cap is <1%)
            arm[labels == i] = 1
            continue
        if area < 800 * sc * sc:
            continue
        # Cap: compact, convex, elongated ~1.5-4:1, not touching the image border.
        if x == 0 or y == 0 or x + w >= w_img or y + h >= h_img:
            continue
        cnts, _ = cv2.findContours((labels == i).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(cnts, key=cv2.contourArea)
        solidity = area / max(cv2.contourArea(cv2.convexHull(cnt)), 1.0)
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        aspect = max(rw, rh) / max(min(rw, rh), 1.0)
        if solidity > 0.85 and 1.5 < aspect < 4.5:
            if cap is None or area > cap[0]:
                cap = (area, cnt)
    if cap is None:
        return None

    # Pen axis from the cap's principal direction.
    pts = cap[1].reshape(-1, 2).astype(np.float32)
    mean = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - mean)
    axis = vt[0]
    proj = (pts - mean) @ axis
    cap_lo, cap_hi = proj.min(), proj.max()

    # The cap sits at one end of the pen; the body extends the other way.
    # Decide which side by looking at where the lighter body continues: the
    # side with more non-table (darker-than-background) pixels near the axis.
    arm_mask = cv2.dilate(arm, np.ones((px(15), px(15)), np.uint8))
    perp = np.array([-axis[1], axis[0]], dtype=np.float32)

    def walk(sign, start, max_len=int(900 * sc)):
        """Distance along the axis (from start) the pen body stays visible."""
        last_pen = 0
        for t in range(1, max_len):
            p = mean + axis * (start + sign * t)
            x, y = int(round(p[0])), int(round(p[1]))
            if not (0 <= x < w_img and 0 <= y < h_img):
                break
            if arm_mask[y, x]:
                return last_pen, True  # hit the arm: end is occluded
            # The pen differs from the local table: black stripes/outline are
            # darker, the white body is brighter. Table reference = brightness
            # sampled 50 px to either side of the axis at this position.
            ref = []
            for s_ in (-px(50), px(50)):
                qx = int(round(p[0] + perp[0] * s_))
                qy = int(round(p[1] + perp[1] * s_))
                if 0 <= qx < w_img and 0 <= qy < h_img and not arm_mask[qy, qx]:
                    ref.append(float(gray[max(qy - px(5), 0):qy + px(5) + 1, max(qx - px(5), 0):qx + px(5) + 1].mean()))
            if not ref:
                continue
            ref = float(np.median(ref))
            r_ = px(6)
            patch = gray[max(y - r_, 0):y + r_ + 1, max(x - r_, 0):x + r_ + 1]
            if patch.min() < 0.8 * ref or patch.max() > 1.12 * ref:
                last_pen = t
            elif t - last_pen > px(200):  # ~200 px (at 1920 wide) of clean table: pen has ended
                return last_pen, False
        return last_pen, False

    len_pos, occ_pos = walk(+1, cap_hi)
    len_neg, occ_neg = walk(-1, cap_lo)
    if len_neg >= len_pos:
        sign, body_len, occluded, cap_end = -1, len_neg, occ_neg, cap_hi
        far = cap_lo - body_len
    else:
        sign, body_len, occluded, cap_end = +1, len_pos, occ_pos, cap_lo
        far = cap_hi + body_len
    # Pen spans [far, cap_end] along the axis (ordered).
    lo, hi = (far, cap_end) if sign == -1 else (cap_end, far)
    lo, hi = min(lo, hi), max(lo, hi)
    mid_t = (lo + hi) / 2.0
    center = mean + axis * mid_t
    end_a = mean + axis * lo
    end_b = mean + axis * hi

    # Refine: the cap blob can include the pen's shadow, which biases the axis.
    # Re-fit the line from real pen pixels (clearly darker or brighter than the
    # table, not soft shadow) in a band around the first estimate.
    hw = max(1.0 * float(np.sqrt(cap[0] / 2.0)), px(15))      # band half-width
    ys, xs = np.mgrid[0:h_img, 0:w_img]
    rel_x, rel_y = xs - mean[0], ys - mean[1]
    t_ = rel_x * axis[0] + rel_y * axis[1]
    d_ = rel_x * perp[0] + rel_y * perp[1]
    along = (t_ >= lo - px(4)) & (t_ <= hi + px(4)) & (arm_mask == 0)
    flank = along & (np.abs(d_) > 1.3 * hw) & (np.abs(d_) < 2.3 * hw)
    band = along & (np.abs(d_) <= hw)
    if flank.sum() > 50 and band.sum() > 50:
        ref = float(np.median(gray[flank]))
        penpix = band & ((gray < 0.65 * ref) | (gray > 1.15 * ref))
        if penpix.sum() > 80:
            P = np.column_stack([xs[penpix], ys[penpix]]).astype(np.float64)
            m2 = P.mean(axis=0)
            ax2 = np.linalg.svd(P - m2, full_matrices=False)[2][0]
            if ax2 @ axis < 0:
                ax2 = -ax2
            if abs(math.degrees(math.acos(min(1.0, float(ax2 @ axis))))) < 15:
                def onto(p):
                    return m2 + ax2 * float((p - m2) @ ax2)
                end_a, end_b = onto(end_a), onto(end_b)
                center = (end_a + end_b) / 2.0
                axis = ax2.astype(np.float32)
                hi, lo = float(np.linalg.norm(end_b - end_a)) / 2, -float(np.linalg.norm(end_b - end_a)) / 2

    # Which end is the cap? (used for a directed arrow; the angle below is undirected)
    cap_c = cap[1].reshape(-1, 2).astype(np.float64).mean(axis=0)
    if np.linalg.norm(cap_c - end_a) <= np.linalg.norm(cap_c - end_b):
        cap_end, far_end = end_a, end_b
    else:
        cap_end, far_end = end_b, end_a

    ang = _wrap90(-math.degrees(math.atan2(axis[1], axis[0])))  # screen angle, CCW
    return {
        "center_px": (float(center[0]), float(center[1])),
        "end_a_px": (float(end_a[0]), float(end_a[1])),
        "end_b_px": (float(end_b[0]), float(end_b[1])),
        "length_px": float(hi - lo),
        "angle_img_deg": float(ang),
        "occluded": bool(occluded),
        "cap_end_px": (float(cap_end[0]), float(cap_end[1])),
        "far_end_px": (float(far_end[0]), float(far_end[1])),
        "axis": (float(axis[0]), float(axis[1])),
        "cap_contour": cap[1],
    }


def to_table(H, pt):
    v = H @ np.array([pt[0], pt[1], 1.0])
    return float(v[0] / v[2]), float(v[1] / v[2])


def base_angle(H, det):
    """Angle of the pen axis in the base frame: 0 = along +X, CCW, -90..90."""
    ax, ay = to_table(H, det["end_a_px"])
    bx, by = to_table(H, det["end_b_px"])
    return _wrap90(math.degrees(math.atan2(by - ay, bx - ax)))


def annotate(img, det):
    out = img.copy()
    fs = max(img.shape[1] / 1920.0 * 1.2, 0.45)   # text size scales with image width
    th = max(int(round(fs * 2.5)), 1)
    if det is None:
        cv2.putText(out, "NO PEN FOUND", (10, int(60 * fs)), cv2.FONT_HERSHEY_SIMPLEX,
                    fs * 1.3, (0, 0, 255), th)
        return out
    a = tuple(int(round(v)) for v in det["end_a_px"])
    b = tuple(int(round(v)) for v in det["end_b_px"])
    c = tuple(int(round(v)) for v in det["center_px"])
    cv2.line(out, a, b, (0, 200, 0), 3)
    cv2.circle(out, c, 10, (0, 0, 255), -1)
    cv2.circle(out, c, 14, (255, 255, 255), 2)
    label = f"center=({c[0]},{c[1]})px angle={det['angle_img_deg']:.1f}deg"
    if det["occluded"]:
        label += "  [one end hidden by arm]"
    cv2.putText(out, label, (10, int(60 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.6, (0, 0, 255), th)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "output" / "marker_detections"))
    ap.add_argument("--calib", help="json with a pixel->table homography per camera")
    ap.add_argument("--cam", help="camera name key in the calib file")
    ap.add_argument("--csv", help="write results to this CSV")
    args = ap.parse_args()

    H = None
    if args.calib:
        if not args.cam:
            sys.exit("--calib needs --cam <name>")
        H = np.array(json.load(open(args.calib))[args.cam]["H"], dtype=float)

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in args.images:
        img = cv2.imread(p)
        if img is None:
            print(f"{p}: cannot read")
            continue
        det = detect_pen(img)
        cv2.imwrite(str(out_dir / (Path(p).stem + "_detected.jpg")), annotate(img, det))
        if det is None:
            print(f"{p}: no pen found")
            rows.append({"image": p, "found": False})
            continue
        row = {"image": p, "found": True,
               "center_u": round(det["center_px"][0], 1),
               "center_v": round(det["center_px"][1], 1),
               "angle_img_deg": round(det["angle_img_deg"], 1),
               "occluded": det["occluded"]}
        msg = (f"{p}: center=({row['center_u']}, {row['center_v']}) px, "
               f"image angle={row['angle_img_deg']} deg, "
               f"visible length={det['length_px']:.0f} px"
               + (" [one end hidden by the arm; center is of the visible part]"
                  if det["occluded"] else ""))
        if H is not None:
            x, y = to_table(H, det["center_px"])
            row.update(x_cm=round(x, 2), y_cm=round(y, 2),
                       angle_base_deg=round(base_angle(H, det), 1))
            msg += f" -> base frame x={row['x_cm']} cm, y={row['y_cm']} cm, angle={row['angle_base_deg']} deg"
        print(msg)
        rows.append(row)

    if args.csv:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "image", k))
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    print(f"annotated images saved in {out_dir}")


if __name__ == "__main__":
    main()
