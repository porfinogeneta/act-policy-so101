#!/usr/bin/env python3
"""Drive the follower, gripper CLOSED and no marker, to the evaluation positions from eval_points.json
and confirm each one with FK of the measured joints.

    ~/anaconda3/envs/lerobot/bin/python go_to_points.py --dry-run     # no hardware: plan + FK check only
    ~/anaconda3/envs/lerobot/bin/python go_to_points.py               # moves the arm (torque ON)

THE ARM MOVES. Keep the table clear, stay next to the robot, be ready to cut power.
For each point: Enter = go there, s = skip, q = quit. Path per point: lift to a hover height above the grip
height (4 cm, more or less where the joint limits require), move in joint space to the hover pose over
the target, descend. The tip height along the whole path is checked with FK before moving. Joint speed is capped (SPEED_DEG_S) and each
command step is limited by max_relative_target. At the end the arm returns to the pose it started in.

After arriving, the joints are read back and FK gives the real (forward, sideways) position of the tip;
the point passes if it is within XY_TOL_CM of the target. Results go to eval_run.json.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gripper_position import ARM_JOINTS, DEFAULT_URDF, gripper_xyz_cm, make_fk  # noqa: E402
from sample_eval_points import IK_ITERS, ORI_WEIGHT, TOL_CM, urdf_limits_deg  # noqa: E402

Z_OFFSET_CM = 1.0         # final height above the training grip height (jaws are closed, keep off the table)
SPEED_DEG_S = 15.0        # max joint speed
HZ = 30.0
MAX_REL_TARGET_DEG = 5.0  # per-command limit enforced by the robot class
CLOSED_GRIPPER = 1.0      # commanded gripper value when closed (the dataset used about 1)
SETTLE_S = 1.0
XY_TOL_CM = 0.5           # |measured - target| in the table plane to count as "this position"
HOVER_OPTIONS_CM = (4.0, 5.0, 6.0, 3.0, 2.0)   # hover height above the grip height; first one that passes the checks
WAYPOINT_TOL_CM = 1.0     # hover waypoints must be this close to where they should be (targets use TOL_CM)
CLEARANCE_CM = 1.0        # along the whole path the tip stays this far above the lower of start / end height
MAX_STEP_DEG = 45.0       # lift / descent may not change any joint by more than this (IK branch flip)


def ik_at(kin, seed_q, xyz_cm, ori_q, ori_weight=ORI_WEIGHT):
    """IK for tip position xyz_cm with the orientation of ori_q. Returns (joints[5], error_cm)."""
    T = kin.forward_kinematics(ori_q).copy()
    T[:3, 3] = np.asarray(xyz_cm) / 100.0
    q = np.asarray(kin.inverse_kinematics(seed_q, T, position_weight=1.0, orientation_weight=ori_weight,
                                          max_iters=IK_ITERS))[:5]
    return q, float(np.linalg.norm(gripper_xyz_cm(kin, q)[0] - np.asarray(xyz_cm)))


def plan(kin, q_cur, q_target, lim):
    """Waypoints from q_cur to q_target: lift, joint-space move between two hover poses, descend.
    Returns (waypoints, hover_cm) for the first hover height that passes every check; raises ValueError
    if none does."""
    last = None
    for hover in HOVER_OPTIONS_CM:
        try:
            return _plan(kin, q_cur, q_target, lim, hover), hover
        except ValueError as e:
            last = e
    raise ValueError(f"no hover height in {HOVER_OPTIONS_CM} works: {last}")


def _plan(kin, q_cur, q_target, lim, hover_cm):
    q_cur = np.asarray(q_cur, float)
    cur, tgt = gripper_xyz_cm(kin, q_cur)[0], gripper_xyz_cm(kin, q_target)[0]
    z_hover = max(tgt[2] + hover_cm, cur[2])                 # never go down on the way
    q_up, e1 = ik_at(kin, q_cur, [cur[0], cur[1], z_hover], q_cur)
    q_hov, e2 = ik_at(kin, q_target, [tgt[0], tgt[1], z_hover], q_target)
    wps = [np.asarray(q_up), np.asarray(q_hov), np.asarray(q_target, float)]
    for q, err in ((q_up, e1), (q_hov, e2)):
        if err > WAYPOINT_TOL_CM:
            raise ValueError(f"hover pose unreachable (FK(IK) error {err:.2f} cm)")
        if np.any(q < lim[0]) or np.any(q > lim[1]):
            raise ValueError(f"hover pose outside the URDF joint limits: {np.round(q).tolist()}")
    # lift and descent must be short (a big jump there means IK switched configuration); the travel may be long
    jump = max(float(np.abs(wps[0] - q_cur).max()), float(np.abs(wps[2] - wps[1]).max()))
    if jump > MAX_STEP_DEG:
        raise ValueError(f"waypoints jump {jump:.0f} deg between neighbours (arm would change configuration)")
    z_floor = min(cur[2], tgt[2]) + CLEARANCE_CM             # tip height along the travel between the hover poses
    for w in np.linspace(0, 1, 25):
        q = wps[0] + (wps[1] - wps[0]) * w
        if np.any(q < lim[0]) or np.any(q > lim[1]):
            raise ValueError("travel leaves the joint limits")
        z = gripper_xyz_cm(kin, q)[0][2]
        if z < z_floor:
            raise ValueError(f"tip would sag to z={z:.1f} cm (floor {z_floor:.1f})")
    return wps


def move(robot, q_from, q_to):
    dur = max(0.5, float(np.abs(q_to - q_from).max()) / SPEED_DEG_S)
    steps = int(dur * HZ)
    for i in range(1, steps + 1):
        q = q_from + (q_to - q_from) * i / steps
        robot.send_action({**{f"{j}.pos": float(v) for j, v in zip(ARM_JOINTS, q)}, "gripper.pos": CLOSED_GRIPPER})
        time.sleep(1.0 / HZ)


def read_q(robot):
    obs = robot.get_observation()
    return np.array([obs[f"{j}.pos"] for j in ARM_JOINTS], float)


def measure(robot, kin):
    time.sleep(SETTLE_S)
    q = np.median([read_q(robot) for _ in range(5)], axis=0)
    xyz = gripper_xyz_cm(kin, q)[0]
    return q, float(xyz[0]), -float(xyz[1]), float(xyz[2])      # q, f, s, z


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", default="eval_points.json")
    ap.add_argument("--only", type=int, nargs="*", help="ids to visit (default all)")
    ap.add_argument("--port", default=os.environ.get("ROBOT_ARM"))
    ap.add_argument("--out", default="eval_run.json")
    ap.add_argument("--dry-run", action="store_true", help="no hardware: plan the paths and FK-check the targets")
    args = ap.parse_args()

    kin = make_fk(DEFAULT_URDF)
    lim = urdf_limits_deg(DEFAULT_URDF)
    lim = (lim[:, 0] + 2.0, lim[:, 1] - 2.0)
    pts = json.load(open(args.points))
    if args.only is not None:
        pts = [p for p in pts if p["id"] in set(args.only)]

    # Re-solve every target with the final height and verify it with FK before anything moves.
    targets = []
    for p in pts:
        q0 = np.array(p["joints"], float)
        q, err = ik_at(kin, q0, [p["f"], -p["s"], p["z"] + Z_OFFSET_CM], q0)
        if err > TOL_CM or np.any(q < lim[0]) or np.any(q > lim[1]):
            sys.exit(f"point {p['id']} is not reachable (FK(IK) error {err:.2f} cm, joints {np.round(q).tolist()})")
        targets.append({**p, "q": q, "z_goal": p["z"] + Z_OFFSET_CM})
    # visit order: nearest neighbour from the point closest to the base, to keep the hops short (ids unchanged)
    left = sorted(targets, key=lambda t: np.hypot(t["f"], t["s"]))
    targets = [left.pop(0)]
    while left:
        nxt = min(left, key=lambda t: np.hypot(t["f"] - targets[-1]["f"], t["s"] - targets[-1]["s"]))
        left.remove(nxt)
        targets.append(nxt)
    print(f"{len(targets)} targets re-solved at grip height + {Z_OFFSET_CM:g} cm; all pass FK(IK) <= {TOL_CM} cm "
          "and the joint limits")

    if args.dry_run:
        q_cur = targets[0]["q"]
        for t in targets:
            wps, hover = plan(kin, q_cur, t["q"], lim)
            steps = [float(np.abs(b - a).max()) for a, b in zip([q_cur] + wps[:-1], wps)]
            fk = gripper_xyz_cm(kin, t["q"])[0]
            print(f"point {t['id']:2d}: target f={t['f']:5.1f} s={t['s']:5.1f} | FK of planned joints "
                  f"f={fk[0]:5.1f} s={-fk[1]:5.1f} z={fk[2]:5.1f} | {len(wps)} waypoints (hover {hover:g} cm), "
                  f"largest joint step {max(steps):.0f} deg, ~{sum(max(s_ / SPEED_DEG_S, 0.5) for s_ in steps):.0f} s")
            q_cur = t["q"]
        print("dry run OK: nothing was moved")
        return

    if not args.port:
        sys.exit("no port: set $ROBOT_ARM or pass --port")
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    robot = SO101Follower(SO101FollowerConfig(port=args.port, id="follower_arm", use_degrees=True,
                                              max_relative_target=MAX_REL_TARGET_DEG))
    robot.connect(calibrate=False)                           # torque ON from here on
    q_start = read_q(robot)
    q_cur = q_start.copy()
    results = []
    try:
        move(robot, q_cur, q_cur)                            # closes the gripper, arm stays put
        for t in targets:
            ans = input(f"\npoint {t['id']}: f={t['f']:.1f} s={t['s']:.1f}   Enter = go, s = skip, q = quit > ").strip()
            if ans == "q":
                break
            if ans == "s":
                continue
            wps, hover = plan(kin, q_cur, t["q"], lim)
            print(f"  path: {len(wps)} waypoints, hover {hover:g} cm")
            for wp in wps:
                move(robot, q_cur, wp)
                q_cur = wp
            q_meas, f, s, z = measure(robot, kin)
            q_cur = q_meas
            err = float(np.hypot(f - t["f"], s - t["s"]))
            ok = err <= XY_TOL_CM
            print(f"  FK of measured joints: f={f:.2f} s={s:.2f} z={z:.2f} | target f={t['f']:.2f} s={t['s']:.2f} "
                  f"| XY error {err:.2f} cm -> {'OK' if ok else 'OFF TARGET'}")
            results.append({"id": t["id"], "f_target": t["f"], "s_target": t["s"], "f_fk": f, "s_fk": s, "z_fk": z,
                            "xy_err_cm": err, "ok": ok, "joints_measured": [float(v) for v in q_meas]})
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        print("returning to the start pose...")
        try:
            q_now = read_q(robot)
            up, _ = ik_at(kin, q_now, gripper_xyz_cm(kin, q_now)[0] + [0, 0, 3.0], q_now)
            move(robot, q_now, up)
            move(robot, up, q_start)
        finally:
            robot.disconnect()                               # torque off: only after the arm is back
        json.dump(results, open(args.out, "w"), indent=2)
        print(f"{sum(r['ok'] for r in results)}/{len(results)} on target; wrote {args.out}")


if __name__ == "__main__":
    main()
