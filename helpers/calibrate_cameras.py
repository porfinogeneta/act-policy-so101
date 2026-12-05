#!/usr/bin/env python3
"""Collect calibration pairs: gripper XY in the robot base frame (forward
kinematics) <-> the gripper tip's pixel in each camera.

For each calibration pose:
  1. put the gripper TIP on the table surface (all points must be at table height),
  2. press SPACE: the script reads the joints, freezes both camera frames,
  3. click the gripper tip in the left frame, then in the right frame.
     If the tip is NOT visible in a camera, press ESC in that window: that camera
     simply gets no point for this pose (the other one still does).
Aim for 8-10 poses spread over the whole area where the pen can be, not on one line.
Keys in the live view: SPACE capture | u undo last | q save & quit.

Run in the lerobot conda env:
    python calibrate_cameras.py [--release]

--release turns the follower's torque OFF so you can move it by hand.
The arm goes limp and can drop under gravity: hold it before you start.
Without --release the script is read-only, and you must move the arm another way.
(Two programs cannot share the serial port, so do not run teleoperate at the same time.)

Output: calib_points.json  ->  then run fit_homography.py
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gripper_position import (DEFAULT_URDF, gripper_xyz_cm, make_fk, open_follower,  # noqa: E402
                              read_joints)

ZOOM = 2  # click windows are shown ZOOM x bigger for accurate clicking


def open_cam(index, w, h):
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        sys.exit(f"cannot open camera index {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    for _ in range(10):
        cap.read()
    ok, f = cap.read()
    if not ok:
        sys.exit(f"camera {index} returned no frames")
    if f.shape[1] != w or f.shape[0] != h:
        print(f"WARNING: camera {index} gives {f.shape[1]}x{f.shape[0]}, not {w}x{h}. "
              "The homography is only valid at the resolution you record with!")
    return cap


def click_point(window, frame):
    """Show the frame zoomed; return the clicked (u, v) in ORIGINAL pixels, or None."""
    shown = cv2.resize(frame, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
    clicked = []

    def cb(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append((x / ZOOM, y / ZOOM))

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, cb)
    while True:
        view = shown.copy()
        if clicked:
            cx, cy = int(clicked[-1][0] * ZOOM), int(clicked[-1][1] * ZOOM)
            cv2.drawMarker(view, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(view, "click gripper tip, ENTER=ok  ESC=skip", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow(window, view)
        k = cv2.waitKey(30) & 0xFF
        if k == 27:
            cv2.destroyWindow(window)
            return None
        if k in (13, 10) and clicked:
            cv2.destroyWindow(window)
            return clicked[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left-index", type=int, default=2)
    ap.add_argument("--right-index", type=int, default=1)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--port", default=os.environ.get("ROBOT_ARM"))
    ap.add_argument("--id", default="follower_arm")
    ap.add_argument("--urdf", default=DEFAULT_URDF)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "calib_points.json"))
    ap.add_argument("--release", action="store_true",
                    help="disable follower torque so it can be moved by hand")
    args = ap.parse_args()
    if not args.port:
        sys.exit("no port: set $ROBOT_ARM or pass --port")

    kin = make_fk(args.urdf)
    robot = open_follower(args.port, args.id)
    if args.release:
        print("Releasing torque in 3 s: HOLD THE ARM.")
        time.sleep(3)
        robot.bus.disable_torque()
    left = open_cam(args.left_index, args.width, args.height)
    right = open_cam(args.right_index, args.width, args.height)

    out = Path(args.out)
    points = json.loads(out.read_text())["points"] if out.exists() else []
    print(f"{len(points)} points already in {out}")

    try:
        while True:
            okl, fl = left.read()
            okr, fr = right.read()
            joints, _ = read_joints(robot)
            xyz, _ = gripper_xyz_cm(kin, joints)
            if okl and okr:
                view = np.hstack([fl, fr]).copy()
                cv2.putText(view, f"x={xyz[0]:.1f} y={xyz[1]:.1f} z={xyz[2]:.1f} cm   "
                            f"points={len(points)}   [SPACE capture, u undo, q quit]",
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imshow("live: left | right", view)
            k = cv2.waitKey(30) & 0xFF
            if k == ord("q"):
                break
            if k == ord("u") and points:
                points.pop()
                print("removed last point")
            if k == ord(" ") and okl and okr:
                joints, _ = read_joints(robot)           # re-read at the moment of capture
                xyz, _ = gripper_xyz_cm(kin, joints)
                pl = click_point("LEFT: click tip (ESC = not visible)", fl)
                pr = click_point("RIGHT: click tip (ESC = not visible)", fr)
                if pl is None and pr is None:
                    print("skipped (tip visible in neither camera)")
                    continue
                points.append({"xyz_cm": [float(v) for v in xyz],
                               "joints_deg": [float(v) for v in joints],
                               "cam_left": list(pl) if pl is not None else None,
                               "cam_right": list(pr) if pr is not None else None})
                print(f"#{len(points)}: x={xyz[0]:.2f} y={xyz[1]:.2f} z={xyz[2]:.2f} cm  "
                      f"left={pl}  right={pr}")
            out.write_text(json.dumps({"width": args.width, "height": args.height,
                                       "points": points}, indent=1))
    finally:
        out.write_text(json.dumps({"width": args.width, "height": args.height,
                                   "points": points}, indent=1))
        left.release()
        right.release()
        cv2.destroyAllWindows()
        robot.bus.disconnect(disable_torque=False)
        print(f"saved {len(points)} points to {out}")


if __name__ == "__main__":
    main()
