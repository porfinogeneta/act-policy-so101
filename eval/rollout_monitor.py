"""Watches a running policy rollout and logs where the grip happened (and how close that is to the
training grips). No hardware code here: `update()` gets the observation + action dict the rollout
already has on each control tick; it never talks to the robot or the cameras.

Frame as everywhere else: f = x_cm (forward), s = -y_cm (sideways), cm, robot base at the origin.
"""
import json
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
# same rule as dataset_coverage.find_grip: the gripper reading stays this far above its command
GRIP_GAP = 3.0
GRIP_HOLD = 10            # ticks the gap must persist
FRESH_CM = 1.5            # chebyshev distance to the nearest training grip above which the spot is "fresh" (3x3 square)


class RolloutMonitor:
    def __init__(self, kin, train, point, log_path):
        self.kin, self.train = kin, np.asarray(train, float)
        self.point, self.log_path = point, Path(log_path)
        self.grip = None
        self._gap_run = 0
        self._recent = deque(maxlen=GRIP_HOLD)          # arm joints of the last ticks (median FK = grip pose)

    def update(self, obs, action):
        """One control tick: detects the grip (once)."""
        try:
            q = np.array([obs[f"{j}.pos"] for j in ARM_JOINTS], float)
        except (KeyError, TypeError):
            return
        self._recent.append(q)
        if self.grip is None and action and "gripper.pos" in action and "gripper.pos" in obs:
            self._gap_run = self._gap_run + 1 if obs["gripper.pos"] - action["gripper.pos"] > GRIP_GAP else 0
            if self._gap_run >= GRIP_HOLD:
                self.grip = self._record_grip()
                print(self._grip_line(self.grip), flush=True)

    def _record_grip(self):
        xyz = np.median([self.kin.forward_kinematics(q)[:3, 3] * 100.0 for q in self._recent], axis=0)
        f, s, z = float(xyz[0]), float(-xyz[1]), float(xyz[2])
        d = self.train - np.array([f, s])
        k = int(np.argmin(np.hypot(*d.T)))
        cheb = float(np.abs(d).max(axis=1).min())
        return {"grip_f": f, "grip_s": s, "grip_z": z,
                "offset_from_target_cm": float(np.hypot(f - self.point["f"], s - self.point["s"])),
                "nearest_euclid_cm": float(np.hypot(*d[k])), "nearest_chebyshev_cm": cheb,
                "nearest_train_f": float(self.train[k, 0]), "nearest_train_s": float(self.train[k, 1]),
                "fresh": cheb > FRESH_CM}

    def _grip_line(self, g):
        return (f"GRIP at point {self.point['id']}: f={g['grip_f']:.2f} s={g['grip_s']:.2f} z={g['grip_z']:.2f} cm "
                f"({g['offset_from_target_cm']:.2f} cm from the target) | nearest training grip "
                f"{g['nearest_euclid_cm']:.2f} cm away (chebyshev {g['nearest_chebyshev_cm']:.2f}, "
                f"at f={g['nearest_train_f']:.2f} s={g['nearest_train_s']:.2f}) | "
                f"{'fresh' if g['fresh'] else 'NOT fresh (a training grip is inside the 3x3 square)'}")

    def finish(self, end_reason):
        """Append this trial's record to the log file and print the outcome."""
        rec = {"set": self.point.get("set"), "point": self.point["id"], "target_f": self.point["f"], "target_s": self.point["s"],
               "time": datetime.now().isoformat(timespec="seconds"), "end_reason": end_reason, "grip": self.grip}
        log = json.load(open(self.log_path)) if self.log_path.exists() else []
        log.append(rec)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(log, open(self.log_path, "w"), indent=1)
        print(f"rollout ended ({end_reason}); " + (f"grip logged" if self.grip else "NO grip detected")
              + f" -> {self.log_path}", flush=True)
