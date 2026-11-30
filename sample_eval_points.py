#!/usr/bin/env python3
"""Randomly pick in-distribution evaluation positions from the legal cells (3x3 rule, inside the
training hull, outside purple/orange) and check each one is reachable with IK and consistent with FK.

    ~/anaconda3/envs/lerobot/bin/python sample_eval_points.py [--n 30] [--seed 0]

For every candidate position (f, s) [cm, forward / sideways]:
  1. target height z from a plane fit of the training grip heights (FK z at the grip frame);
  2. IK seeded with the joints of the nearest training grip, target orientation = that grip's;
  3. FK of the IK solution must land within TOL_CM of the target;
  4. joints must be inside the URDF limits (minus LIMIT_MARGIN_DEG) and inside the range seen at
     the training grips (plus ENVELOPE_MARGIN_DEG).
Chosen positions are at least SQUARE_CM apart (Chebyshev) so their 3x3 squares do not overlap.
Writes eval_points.json and eval_points.png.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_logic as pl  # noqa: E402
from gripper_position import ARM_JOINTS, DEFAULT_URDF, gripper_xyz_cm, make_fk  # noqa: E402

TOL_CM = 0.3               # FK(IK(target)) must be this close to the target
LIMIT_MARGIN_DEG = 2.0
ENVELOPE_MARGIN_DEG = 10.0
IK_ITERS = 30
ORI_WEIGHT = 0.1           # keep the training grip orientation (soft)
GRID_CM = 0.5


def urdf_limits_deg(urdf):
    txt = Path(urdf).read_text()
    lim = {}
    for j in ARM_JOINTS:
        m = re.search(rf'<joint name="{j}".*?<limit[^>]*lower="([-\d.]+)" upper="([-\d.]+)"', txt, re.S)
        lim[j] = (np.rad2deg(float(m.group(1))), np.rad2deg(float(m.group(2))))
    return np.array([lim[j] for j in ARM_JOINTS])          # (5, 2)


def training_grips(repo_id, held_out):
    """Per training episode with a grip: (f, s, z, joints[5]) at the grip frame."""
    from dataset_coverage import GRIP_HOLD, find_grip
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(repo_id)
    df = ds.hf_dataset.with_format(None).to_pandas()
    kin = make_fk(DEFAULT_URDF)
    rows = []
    for e in range(ds.meta.total_episodes):
        if e in held_out:
            continue
        d = df[df.episode_index == e]
        act, st = np.stack(d.action.values), np.stack(d["observation.state"].values)
        gi = find_grip(act, st)
        if gi is None:
            continue
        xyz = np.median([gripper_xyz_cm(kin, st[k, :5])[0] for k in range(gi, gi + GRIP_HOLD)], axis=0)
        q = np.median(st[gi:gi + GRIP_HOLD, :5], axis=0)
        rows.append((xyz[0], -xyz[1], xyz[2], *q))
    return np.array(rows)


class Reach:
    def __init__(self, grips):
        self.kin = make_fk(DEFAULT_URDF)
        self.n_dropped = int((grips[:, 2] > pl.Z_MAX_CM).sum())   # grip frame found too high: unreliable
        grips = grips[grips[:, 2] <= pl.Z_MAX_CM]
        self.grips = grips                                   # columns: f, s, z, q0..q4
        A = np.c_[np.ones(len(grips)), grips[:, 0], grips[:, 1]]
        self.zfit, *_ = np.linalg.lstsq(A, grips[:, 2], rcond=None)
        self.z_resid = float((A @ self.zfit - grips[:, 2]).std())
        lim = urdf_limits_deg(DEFAULT_URDF)
        self.lim = (lim[:, 0] + LIMIT_MARGIN_DEG, lim[:, 1] - LIMIT_MARGIN_DEG)
        q = grips[:, 3:]
        self.env = (q.min(0) - ENVELOPE_MARGIN_DEG, q.max(0) + ENVELOPE_MARGIN_DEG)

    def z_at(self, f, s):
        return float(self.zfit @ [1.0, f, s])

    def check(self, f, s, z=None):
        """Dict with ok, err_cm, joints, reasons."""
        z = self.z_at(f, s) if z is None else z
        k = int(np.argmin(np.hypot(self.grips[:, 0] - f, self.grips[:, 1] - s)))
        seed = self.grips[k, 3:]
        T = self.kin.forward_kinematics(seed).copy()
        T[:3, 3] = np.array([f, -s, z]) / 100.0
        q = np.asarray(self.kin.inverse_kinematics(seed, T, position_weight=1.0,
                                                   orientation_weight=ORI_WEIGHT, max_iters=IK_ITERS))[:5]
        xyz, _ = gripper_xyz_cm(self.kin, q)
        err = float(np.linalg.norm(xyz - np.array([f, -s, z])))
        reasons = []
        if err > TOL_CM:
            reasons.append(f"FK(IK) is {err:.2f} cm from the target")
        for i, j in enumerate(ARM_JOINTS):
            if not self.lim[0][i] <= q[i] <= self.lim[1][i]:
                reasons.append(f"{j}={q[i]:.0f} outside the URDF limits")
            elif not self.env[0][i] <= q[i] <= self.env[1][i]:
                reasons.append(f"{j}={q[i]:.0f} outside the training range")
        return {"ok": not reasons, "err_cm": err, "z": z, "joints": [float(v) for v in q],
                "max_dev_deg": float(np.abs(q - seed).max()), "reasons": reasons}


def candidates(train):
    cells = []
    for f in np.arange(10, 45, GRID_CM):
        for s in np.arange(-20, 14, GRID_CM):
            if pl.region_of(f, s) is None and pl.in_hull(train, f, s) and pl.assess("indist", train, f, s).legal:
                cells.append((float(f), float(s)))
    return cells


def sample(cells, reach, n, seed):
    """Largest minimum separation (3.0 cm down to 1.0 cm) that still yields n positions."""
    best = None
    for min_sep in np.arange(pl.SQUARE_CM, 0.99, -0.25):
        chosen, rejected = _sample(cells, reach, n, seed, float(min_sep))
        best = (chosen, rejected, float(min_sep))
        if len(chosen) == n:
            break
    return best


def _sample(cells, reach, n, seed, min_sep):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(cells))
    chosen, rejected = [], []
    for i in order:
        f, s = cells[i]
        if any(max(abs(f - c["f"]), abs(s - c["s"])) < min_sep for c in chosen):
            continue
        r = reach.check(f, s)
        if r["ok"]:
            chosen.append({"f": f, "s": s, **r})
            if len(chosen) == n:
                break
        else:
            rejected.append({"f": f, "s": s, **r})
    return chosen, rejected


def plot(train, chosen, rejected, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(8, 7.5))
    for name, c in (("purple", "#7a3fd0"), ("orange", "#e8890c")):
        (s0, s1), (f0, f1) = pl.REGIONS[name]
        ax.add_patch(Rectangle((s0, f0), s1 - s0, f1 - f0, fc=c, alpha=.15, ec=c, lw=1.5))
    ax.scatter(train[:, 1], train[:, 0], s=45, color="#2a7fff", ec="white", lw=.8, zorder=4,
               label=f"training ({len(train)})")
    if rejected:
        ax.scatter([r["s"] for r in rejected], [r["f"] for r in rejected], marker="x", s=25, color="#d73027",
                   zorder=5, label=f"rejected by IK/FK check ({len(rejected)} tried)")
    for i, c in enumerate(chosen):
        ax.add_patch(Rectangle((c["s"] - 1.5, c["f"] - 1.5), 3, 3, fc="none", ec="#1a9850", lw=1, zorder=5))
        ax.scatter(c["s"], c["f"], s=60, color="#1a9850", marker="D", ec="k", lw=.8, zorder=6)
        ax.annotate(str(i), (c["s"], c["f"]), xytext=(5, 5), textcoords="offset points", fontsize=9,
                    fontweight="bold", zorder=7)
    ax.scatter([], [], s=60, color="#1a9850", marker="D", ec="k", label=f"eval positions ({len(chosen)}), 3x3 square")
    ax.scatter([0], [0], marker="s", s=100, color="k")
    ax.annotate("base", (0, 0), xytext=(8, -14), textcoords="offset points")
    ax.axvline(0, color=".6", ls="--", lw=1)
    ax.set_xlim(-24, 14); ax.set_ylim(-3, 45); ax.set_aspect("equal"); ax.grid(alpha=.3)
    ax.set_xlabel("sideways [cm]   (left -  |  right +)"); ax.set_ylabel("forward [cm]")
    ax.set_title("In-distribution evaluation positions"); ax.legend(loc="lower left", fontsize=8)
    fig.savefig(out, dpi=130, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", default="szymmon/pick_marker_20261124_175335")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="eval_points")
    args = ap.parse_args()

    held = set(json.load(open("held_out_episodes.json")))
    train = pl.load_training()
    grips = training_grips(args.repo_id, held)
    reach = Reach(grips)
    print(f"{len(grips)} training grips with joints, {reach.n_dropped} dropped (z > {pl.Z_MAX_CM} cm); "
          f"grip height z = plane fit, residual SD {reach.z_resid:.2f} cm")
    cells = candidates(train)
    chosen, rejected, min_sep = sample(cells, reach, args.n, args.seed)
    print(f"{len(cells)} legal cells; chose {len(chosen)} of {args.n} with min separation {min_sep:g} cm "
          f"({len(rejected)} candidates failed IK/FK)")
    if len(chosen) < args.n:
        print("!! fewer positions than requested even at 1 cm separation")
    if chosen:
        print(f"FK(IK) error max {max(c['err_cm'] for c in chosen):.2f} cm; IK joints vs nearest training grip, "
              f"max deviation {max(c['max_dev_deg'] for c in chosen):.0f} deg")
    out = [{"id": i, "f": c["f"], "s": c["s"], "z": c["z"], "joints": c["joints"], "fk_err_cm": c["err_cm"], "max_dev_deg": c["max_dev_deg"],
            "nearest_cheb": pl.nearest_chebyshev(train, c["f"], c["s"])} for i, c in enumerate(chosen)]
    json.dump(out, open(f"{args.out}.json", "w"), indent=2)
    plot(train, chosen, rejected, f"{args.out}.png")
    print(f"wrote {args.out}.json, {args.out}.png")


if __name__ == "__main__":
    main()
