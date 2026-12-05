#!/usr/bin/env python3
"""Read the SO101 follower's joint angles and print the gripper position in the
robot BASE frame (forward kinematics from the URDF).

READ-ONLY: it connects to the motor bus and only reads positions. It does not
change torque, PID gains or calibration, so the arm keeps whatever state it is in.

Run inside the lerobot conda env (needs lerobot + placo):
    conda activate lerobot
    python gripper_position.py                 # print once
    python gripper_position.py --watch         # live readout, Ctrl+C to stop
    python gripper_position.py --urdf-only --joints 0 0 0 0 0   # no hardware: FK of given angles

Base frame (URDF base_link): +X forward, +Y left, +Z up. Output is in cm.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
DEFAULT_URDF = "/Users/szymon/Documents/robotics/SO101/so101_new_calib.urdf"


def make_fk(urdf):
    from lerobot.model.kinematics import RobotKinematics
    return RobotKinematics(urdf_path=urdf, target_frame_name="gripper_frame_link",
                           joint_names=ARM_JOINTS)


def gripper_xyz_cm(kin, joints_deg):
    T = kin.forward_kinematics(np.asarray(joints_deg, dtype=float))
    return T[:3, 3] * 100.0, T


def open_follower(port, robot_id):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    robot = SO101Follower(SO101FollowerConfig(port=port, id=robot_id, use_degrees=True))
    robot.bus.connect()  # NOT robot.connect(): that would write torque/PID settings
    if not robot.is_calibrated:
        print("WARNING: motor calibration differs from the calibration file; "
              "joint angles (and therefore XY) may be wrong.", file=sys.stderr)
    return robot


def read_joints(robot):
    pos = robot.bus.sync_read("Present_Position")
    return np.array([pos[j] for j in ARM_JOINTS]), float(pos["gripper"])


def fmt(joints, grip, xyz):
    j = " ".join(f"{v:7.1f}" for v in joints)
    return (f"joints[deg] {j} | gripper {grip:5.1f} | "
            f"x={xyz[0]:6.2f} cm  y={xyz[1]:6.2f} cm  z={xyz[2]:6.2f} cm")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=os.environ.get("ROBOT_ARM"),
                    help="follower serial port (default: $ROBOT_ARM)")
    ap.add_argument("--id", default="follower_arm", help="robot id = calibration file name")
    ap.add_argument("--urdf", default=DEFAULT_URDF)
    ap.add_argument("--watch", action="store_true", help="keep printing until Ctrl+C")
    ap.add_argument("--urdf-only", action="store_true",
                    help="no hardware: compute FK for --joints")
    ap.add_argument("--joints", type=float, nargs=5, metavar="DEG",
                    help="with --urdf-only: pan lift elbow wrist_flex wrist_roll in degrees")
    args = ap.parse_args()

    if not Path(args.urdf).is_file():
        sys.exit(f"URDF not found: {args.urdf}")
    kin = make_fk(args.urdf)

    if args.urdf_only:
        if args.joints is None:
            sys.exit("--urdf-only needs --joints")
        xyz, _ = gripper_xyz_cm(kin, args.joints)
        print(fmt(np.array(args.joints), float("nan"), xyz))
        return

    if not args.port:
        sys.exit("no port: set $ROBOT_ARM or pass --port")
    robot = open_follower(args.port, args.id)
    try:
        while True:
            joints, grip = read_joints(robot)
            xyz, _ = gripper_xyz_cm(kin, joints)
            print(fmt(joints, grip, xyz))
            if not args.watch:
                break
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        robot.bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
