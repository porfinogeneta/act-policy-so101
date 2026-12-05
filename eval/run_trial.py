#!/usr/bin/env python3
"""One evaluation trial: show the position, let the user place the marker, then run the policy.

    ~/anaconda3/envs/lerobot/bin/python eval/run_trial.py --point 5 [--set indist|orange|purple] [--policy szymmon/act_so101_marker_held_out]
    ~/anaconda3/envs/lerobot/bin/python eval/run_trial.py --point 5 --dry-run     # no hardware

THE ARM MOVES (torque ON). Sequence:
  1. The arm (gripper closed) drives from its current pose, which becomes HOME, to eval point --point and
     prints the FK check of where it actually is.  h during the move = abort and go home.
  2. It waits there. Put the marker under the closed gripper (the gripper is the position reference).
  3. h = the arm goes back to HOME.
  4. e = the script lets go of the arm (torque stays ON) and runs `lerobot-rollout` with the policy.
     q = go home and quit without running the model.
  During the rollout the grip is detected (same rule as the training data); its position and the distance
  to the nearest training grip are printed and appended to --log (eval/results/rollout_log.json).
  c during the rollout = stop it gracefully (no Ctrl+C needed); its full output is saved to
  eval/results/rollout_logs/point<id>_<time>.log.
  The rollout is recorded (sentry strategy) to the local dataset --dataset; at the very end the script asks
  whether to upload it to the Hub (private). --no-record turns recording off.
  The script ends when the rollout ends. Keep the table clear and be ready to cut power.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "helpers"))
from go_to_points import (HomeRequested, KeyWatcher, go_home, lim_from_urdf, measure, move, plan,  # noqa: E402
                          read_q, solve_target, XY_TOL_CM, MAX_REL_TARGET_DEG)
from gripper_position import DEFAULT_URDF, make_fk  # noqa: E402

DEFAULT_POLICY = "szymmon/act_so101_marker_held_out"
DEFAULT_TASK = "Grab the marker and place it in the container"
DEFAULT_DURATION_S = 60
# Same names/indices as the rollout command in commands.md (current mapping).
CAMERAS = {"cam_left": 2, "cam_right": 1, "cam_gripper": 0}


POINT_SETS = {"indist": "eval_points.json", "orange": "eval_points_orange.json",
              "purple": "eval_points_purple.json"}   # in eval/results/
DEFAULT_DATASET = "szymmon/rollout_act_so101_marker_held_out"     # lerobot requires the name to start with rollout_


def hf_dataset_dir(repo_id):
    from lerobot.utils.constants import HF_LEROBOT_HOME
    return Path(HF_LEROBOT_HOME) / repo_id


def build_rollout_cmd(policy, port, duration_s=DEFAULT_DURATION_S, task=DEFAULT_TASK, cameras=CAMERAS,
                      exe=None, dataset_repo=None, resume=False):
    """argv for lerobot-rollout, matching the command in commands.md."""
    exe = exe or [sys.executable, str(HERE / "rollout_monitored.py")]    # lerobot-rollout + eval monitor
    exe = [exe] if isinstance(exe, str) else list(exe)
    cams = ", ".join(f"{n}: {{type: opencv, index_or_path: {i}, width: 640, height: 480, fps: 30}}"
                     for n, i in cameras.items())
    # sentry = continuous recording; the upload is NOT done by the rollout (push_to_hub=false), the script asks
    # at the very end (offer_upload). no_stamp keeps the name fixed (lerobot
    # would append a timestamp = a new dataset per run); resume appends to it once it exists locally
    # (resume needs an explicit root: lerobot refuses to write into the Hub snapshot cache)
    record = ["--strategy.type=sentry", f"--dataset.repo_id={dataset_repo}", "--dataset.private=true",
              "--dataset.push_to_hub=false", "--dataset.no_stamp=true",
              f"--dataset.root={hf_dataset_dir(dataset_repo)}"] + (["--resume=true"] if resume else []) if dataset_repo else []
    return [*exe, *record,
            "--robot.type=so101_follower", f"--robot.port={port}", "--robot.id=follower_arm",
            f"--robot.cameras={{{cams}}}",
            f"--policy.path={policy}", f"--task={task}", f"--duration={duration_s}"]


def wait_for(keys, allowed, prompt):
    """Block until one of the keys in `allowed` is pressed. Returns it."""
    print(prompt, flush=True)
    while True:
        ch = (keys.pressed() or "").lower()
        if ch and ch in allowed:         # `ch` is "" when nothing was pressed, and "" in "h" is True
            return ch
        time.sleep(0.05)


STOP_GRACE_S = 20      # after c (SIGINT) the rollout gets this long to return the arm and shut down


def push_dataset(repo_id):
    """Upload the local dataset (all its not yet uploaded episodes) to the Hub as a PRIVATE repo."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    LeRobotDataset(repo_id, root=hf_dataset_dir(repo_id)).push_to_hub(private=True)


def offer_upload(repo_id, ask=input, push=push_dataset):
    """Ask whether to upload the recorded dataset to the Hub. n / Enter = keep it local only (it is uploaded
    together with the next trial you answer y for). Returns True if it was uploaded."""
    try:
        answer = ask(f"\nUpload the dataset {repo_id} (private) to the Hub now? [y/N] ")
    except (KeyboardInterrupt, EOFError):
        answer = ""
    if answer.strip().lower() != "y":
        print(f"not uploaded: the episodes stay in the local dataset {repo_id}")
        return False
    try:
        push(repo_id)
    except Exception as e:                      # no network, not logged in...: say so, the data is safe locally
        print(f"upload failed ({type(e).__name__}: {e}); the dataset is still local, run the trial again or push it by hand")
        return False
    print(f"uploaded {repo_id} to the Hub (private)")
    return True


def run_rollout(cmd, env, log_path, keys):
    """Run the rollout as a child process: its output goes to the terminal AND to `log_path`.
    c = stop it gracefully (SIGINT, same as one Ctrl+C: it returns the arm and disconnects).
    Returns the child's exit code."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, env={**os.environ, **env, "PYTHONUNBUFFERED": "1"}, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def pump():
        with open(log_path, "w") as f:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                f.write(line)
                f.flush()

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    stopping = None
    while proc.poll() is None:
        if stopping is None and (keys.pressed() or "").lower() == "c":
            print("\nc pressed: stopping the rollout gracefully (arm returns to its start pose)...", flush=True)
            proc.send_signal(signal.SIGINT)
            stopping = time.time()
        if stopping is not None and time.time() - stopping > STOP_GRACE_S:
            print(f"rollout did not stop within {STOP_GRACE_S} s: terminating it", flush=True)
            proc.terminate()
            stopping = float("inf")
        time.sleep(0.05)
    t.join(timeout=5)
    print(f"logs saved to {log_path}", flush=True)
    return proc.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--point", type=int, required=True, help="id of the point in the chosen set")
    ap.add_argument("--set", choices=list(POINT_SETS), default="indist",
                    help="which evaluation set: indist (30 in-distribution points), orange (20 held-out middle-hole points) or purple (10 held-out left-strip points)")
    ap.add_argument("--points", help="override the points file (default: the file of --set)")
    ap.add_argument("--policy", default=DEFAULT_POLICY)
    ap.add_argument("--duration", type=float, default=DEFAULT_DURATION_S, help="rollout length [s]")
    ap.add_argument("--log", default=str(HERE / "results" / "rollout_log.json"),
                    help="where the grip / end-of-rollout records are appended")
    ap.add_argument("--dataset", default=DEFAULT_DATASET,
                    help="dataset the rollout is recorded to (sentry strategy); uploaded to the Hub (PRIVATE) only if you answer y at the end")
    ap.add_argument("--no-record", action="store_true", help="plain rollout: no recording, no upload")
    ap.add_argument("--port", default=os.environ.get("ROBOT_ARM"))
    ap.add_argument("--dry-run", action="store_true", help="no hardware: plan the move, print the rollout command")
    ap.add_argument("--start-joints", type=float, nargs=5, metavar="DEG",
                    help="with --dry-run: plan from this start pose (pan lift elbow wrist_flex wrist_roll)")
    args = ap.parse_args()

    kin = make_fk(DEFAULT_URDF)
    lim = lim_from_urdf()
    points_file = args.points or str(HERE / "results" / POINT_SETS[args.set])
    pts = [p for p in json.load(open(points_file)) if p["id"] == args.point]
    if not pts:
        sys.exit(f"no point with id {args.point} in {points_file}")
    try:
        t = solve_target(kin, lim, pts[0])
    except ValueError as e:
        sys.exit(str(e))
    repo = None if args.no_record else args.dataset
    resume = bool(repo) and hf_dataset_dir(repo).exists()
    cmd = build_rollout_cmd(args.policy, args.port or "$ROBOT_ARM", args.duration, dataset_repo=repo, resume=resume)
    print(f"[{args.set}] point {t['id']}: f={t['f']:.1f} s={t['s']:.1f} (tip height z={t["z_goal"]:g} cm)\nrollout: {' '.join(cmd)}")

    if args.dry_run:
        q0 = np.array(args.start_joints, float) if args.start_joints else t["q"]   # default: the target pose itself
        wps, hover = plan(kin, q0, t["q"], lim)
        print(f"dry run OK: path has {len(wps)} waypoints (hover {hover:g} cm); nothing was moved")
        return
    if not args.port:
        sys.exit("no port: set $ROBOT_ARM or pass --port")
    if not sys.stdin.isatty():
        sys.exit("run this in a real terminal (it reads single key presses)")

    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    robot = SO101Follower(SO101FollowerConfig(port=args.port, id="follower_arm", use_degrees=True,
                                              max_relative_target=MAX_REL_TARGET_DEG))
    robot.connect(calibrate=False)                           # torque ON from here on
    connected = True
    q_home = read_q(robot)
    q_cur = q_home.copy()
    run_model = False
    try:
        move(robot, q_cur, q_cur)                            # closes the gripper, arm stays put
        wps, hover = plan(kin, q_cur, t["q"], lim)
        print(f"going to the point: {len(wps)} waypoints, hover {hover:g} cm. Press h to abort and go home")
        arrived = True
        try:
            with KeyWatcher() as keys:
                for k, wp in enumerate(wps):
                    move(robot, q_cur, wp, kin, keys, label=f"wp{k + 1}/{len(wps)} ")
                    q_cur = wp
        except HomeRequested:
            print("h pressed: aborting, going home")
            go_home(robot, kin, q_home)
            arrived = False
        if arrived:
            q_meas, f, s, z = measure(robot, kin)
            err = float(np.hypot(f - t["f"], s - t["s"]))
            print(f"FINAL target f={t['f']:.2f} s={t['s']:.2f} | FK of measured f={f:.2f} s={s:.2f} z={z:.2f} "
                  f"| XY error {err:.2f} cm -> {'OK' if err <= XY_TOL_CM else 'OFF TARGET'}")
            with KeyWatcher() as keys:
                wait_for(keys, "h", "\nPut the marker under the gripper, then press h (the arm goes home)")
            go_home(robot, kin, q_home)
        with KeyWatcher() as keys:
            run_model = wait_for(keys, "eq", "\nArm is home. Press e to start the model, q to quit") == "e"
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        if connected:
            try:
                if not run_model:
                    go_home(robot, kin, q_home)
            finally:
                # torque stays ON for the hand-over when the model runs; otherwise switch it off at home
                robot.bus.disconnect(disable_torque=not run_model)
    if run_model:
        print("starting the policy... press c to stop it gracefully and save the logs")
        monitor = {"point": {"id": t["id"], "set": args.set, "f": t["f"], "s": t["s"]},
                   "log": args.log}
        log_file = HERE / "results" / "rollout_logs" / f"point{t['id']}_{datetime.now():%Y%m%d_%H%M%S}.log"
        with KeyWatcher() as keys:
            rc = run_rollout(cmd, {"EVAL_MONITOR": json.dumps(monitor)}, log_file, keys)
        if repo and rc == 0:
            offer_upload(repo)
        elif repo:
            print(f"rollout exited with code {rc}: not offering the upload (the local dataset {repo} may be incomplete)")
        sys.exit(rc)


if __name__ == "__main__":
    main()
