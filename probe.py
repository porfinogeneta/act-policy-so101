#!/usr/bin/env python3
"""Live probe for IN-DISTRIBUTION test positions (see probe_design.md).

Shows where the follower's gripper is, whether it is a legal in-distribution position (3x3 rule,
inside the training hull, outside the purple and orange regions), and, for orientation, how far it
is from the purple / orange boundaries (put tape where it says ON BOUNDARY).
Purple and orange are not probed: every position inside them is out of distribution by construction.

READ-ONLY: only reads joint positions (no torque / PID / calibration writes).

    ~/anaconda3/envs/lerobot/bin/python probe.py

Keys:  s = save this pose        p = photograph the marker (after placing it) and attach the
       photos to the last saved pose        q = quit

Frame: f = forward = x, s = sideways = -y, cm, robot base at the origin.
"""
import argparse
import json
import os
import select
import sys
import termios
import time
import tty
from datetime import datetime
from pathlib import Path

import numpy as np

import probe_logic as pl

# Current camera mapping (the dataset was recorded with a different one, 0/2: names are what matter).
# cam_gripper = 0 is not photographed.
CAMERAS = {"cam_left": 2, "cam_right": 1}
LIVE_HZ = 5.0
MODE = "indist"


def format_line(xyz_cm, a):
    f, s, z = float(xyz_cm[0]), -float(xyz_cm[1]), float(xyz_cm[2])
    parts = [f"f={f:6.2f} s={s:6.2f} z={z:5.1f}"]
    for r, (d, edge) in a.regions.items():
        state = "inside " if d >= 0 else "outside"
        mark = " ON BOUNDARY" if r in a.on_boundary else ""
        parts.append(f"{r}: {state} {abs(d):4.1f} cm ({edge}){mark}")
    parts.append(f"nearest train {a.nearest_cheb:4.1f} cm")
    parts.append("LEGAL" if a.legal else "NOT LEGAL: " + "; ".join(a.reasons))
    line = " | ".join(parts)
    if z > pl.Z_MAX_CM:
        line += f" | TIP HIGH z={z:.1f}"
    return line


def _load(path):
    p = Path(path)
    if not p.exists():
        return []
    data = json.loads(p.read_text())
    if not isinstance(data, list):
        raise ValueError(f"{path} is not a JSON list; refusing to overwrite it")
    return data


def _write(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def append_probe(path, record):
    """Append a record, return its id. Creates the file; refuses a file that is not a JSON list."""
    data = _load(path)
    record = dict(record, id=len(data), photos=record.get("photos", {}))
    data.append(record)
    _write(path, data)
    return record["id"]


def attach_photos(path, probe_id, photos):
    data = _load(path)
    for rec in data:
        if rec.get("id") == probe_id:
            rec["photos"] = photos
            _write(path, data)
            return
    raise KeyError(f"no probe with id {probe_id} in {path}")


def capture_photos(probe_id, out_dir, cameras=CAMERAS):
    """Save probe_<id>_<cam>.jpg per camera; None for a camera that failed."""
    import cv2
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = {}
    for name, idx in cameras.items():
        cap = cv2.VideoCapture(idx)
        ok, frame = False, None
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            for _ in range(10):          # let auto-exposure settle
                ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            print(f"\n!! could not read {name} (index {idx})")
            out[name] = None
            continue
        path = str(Path(out_dir) / f"probe_{probe_id}_{name}.jpg")
        cv2.imwrite(path, frame)
        out[name] = path
    return out


def _key():
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.read(1)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=os.environ.get("ROBOT_ARM"))
    ap.add_argument("--probes", default="probes.json")
    ap.add_argument("--photos-dir", default="probe_photos")
    args = ap.parse_args()
    if not args.port:
        sys.exit("no port: set $ROBOT_ARM or pass --port")

    from gripper_position import DEFAULT_URDF, gripper_xyz_cm, make_fk, open_follower, read_joints
    train = pl.load_training()
    kin = make_fk(DEFAULT_URDF)
    robot = open_follower(args.port, "follower_arm")
    print(f"{len(train)} training grips, square {pl.SQUARE_CM:g}x{pl.SQUARE_CM:g} cm. "
          "Keys: s save pose, p photos of the placed marker, q quit")
    last_id = None
    old = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin.fileno())
        while True:
            joints, grip = read_joints(robot)
            xyz, _ = gripper_xyz_cm(kin, joints)
            f, s = float(xyz[0]), -float(xyz[1])
            a = pl.assess(MODE, train, f, s)
            print("\r\x1b[K" + format_line(xyz, a), end="", flush=True)
            k = _key()
            if k == "q":
                break
            if k == "s":
                last_id = append_probe(args.probes, {
                    "mode": MODE, "joints": [float(j) for j in joints], "gripper": float(grip),
                    "f": f, "s": s, "z": float(xyz[2]), "legal": a.legal, "reasons": a.reasons,
                    "nearest_cheb": a.nearest_cheb,
                    "regions": {r: {"signed_distance": d, "edge": e} for r, (d, e) in a.regions.items()},
                    "timestamp": datetime.now().isoformat(timespec="seconds")})
                print(f"\n saved probe {last_id} ({'legal' if a.legal else 'NOT legal'}). "
                      "Move the arm away, place the marker, press p.")
            elif k == "p":
                if last_id is None:
                    print("\n nothing saved yet: press s first")
                else:
                    photos = capture_photos(last_id, args.photos_dir)
                    attach_photos(args.probes, last_id, photos)
                    print(f"\n photos for probe {last_id}: {photos}")
            time.sleep(1.0 / LIVE_HZ)
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        robot.bus.disconnect(disable_torque=False)
        print()


if __name__ == "__main__":
    main()
