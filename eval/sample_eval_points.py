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

HELPERS = Path(__file__).resolve().parent.parent / "helpers"
sys.path.insert(0, str(HELPERS))
HERE = Path(__file__).resolve().parent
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

    def check(self, f, s, z=None, seed=None, iters=IK_ITERS):
        """Dict with ok, err_cm, joints, reasons. `seed`: IK start joints (default: nearest training grip)."""
        z = self.z_at(f, s) if z is None else z
        k = int(np.argmin(np.hypot(self.grips[:, 0] - f, self.grips[:, 1] - s)))
        seed = self.grips[k, 3:] if seed is None else np.asarray(seed, float)
        T = self.kin.forward_kinematics(seed).copy()
        T[:3, 3] = np.array([f, -s, z]) / 100.0
        q = np.asarray(self.kin.inverse_kinematics(seed, T, position_weight=1.0,
                                                   orientation_weight=ORI_WEIGHT, max_iters=iters))[:5]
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


def candidates(train, region=None):
    """Legal grid cells: for a held-out `region` ("orange"/"purple") the cells inside it that satisfy the 3x3 rule,
    otherwise the in-distribution cells (inside the hull, outside both regions)."""
    cells = []
    if region:
        (s0, s1), (f0, f1) = pl.REGIONS[region]
        for f in np.arange(f0, f1 + 1e-9, GRID_CM):
            for s in np.arange(s0, s1 + 1e-9, GRID_CM):
                if pl.assess(region, train, f, s).legal:
                    cells.append((float(f), float(s)))
        return cells
    for f in np.arange(10, 45, GRID_CM):
        for s in np.arange(-20, 14, GRID_CM):
            if pl.region_of(f, s) is None and pl.in_hull(train, f, s) and pl.assess("indist", train, f, s).legal:
                cells.append((float(f), float(s)))
    return cells


def sample_spread(cells, reach, n, seed):
    """For a region where few cells are reachable: keep the cells that pass IK/FK, then pick n of them by
    farthest-point sampling (each new point maximises its Chebyshev distance to the chosen ones)."""
    rng = np.random.default_rng(seed)
    ok, rejected = [], []
    for f, s in cells:
        r = reach.check(f, s)
        (ok if r["ok"] else rejected).append({"f": f, "s": s, **r})
    chosen = [ok[int(rng.integers(len(ok)))]]
    while len(chosen) < min(n, len(ok)):
        d = [min(max(abs(c["f"] - k["f"]), abs(c["s"] - k["s"])) for k in chosen) for c in ok]
        chosen.append(ok[int(np.argmax(d))])
    chosen.sort(key=lambda c: (c["f"], c["s"]))
    min_sep = min((max(abs(a["f"] - b["f"]), abs(a["s"] - b["s"])) for i, a in enumerate(chosen) for b in chosen[:i]),
                  default=0.0)
    print(f"{len(ok)} of {len(cells)} legal cells are reachable")
    return chosen, rejected, float(min_sep)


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


def plot(train, chosen, rejected, out, chosen_orange=(), chosen_purple=(), table=True):
    """Left: map (each eval point is a numbered circle, nothing overlaps its number). Right: id -> f, s table."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    fig = plt.figure(figsize=(14, 11) if table else (9, 11))
    ax = fig.add_axes([0.05, 0.07, 0.62, 0.86] if table else [0.09, 0.07, 0.88, 0.86])
    lat_f, lat_s = np.arange(5, 50, .5), np.arange(-20, 10, .5)
    for name, c in (("purple", "#7a3fd0"), ("orange", "#e8890c")):
        (s0, s1), (f0, f1) = pl.REGIONS[name]
        ax.add_patch(Rectangle((s0 - .25, f0 - .25), s1 - s0 + .5, f1 - f0 + .5, fc=c, alpha=.12, ec="none",
                               zorder=1))      # cell footprint (0.5 cm cells), so fill and outline coincide
        ax.text((s0 + s1) / 2, 41.4, f"{name}\n(held out)", ha="center", va="top", color=c,
                fontsize=10, zorder=2)
        # outline = the part that is legal under the 3x3 rule (no training grip within 1.5 cm)
        ss, ff = lat_s[(lat_s >= s0) & (lat_s <= s1)], lat_f[(lat_f >= f0) & (lat_f <= f1)]
        legal = np.array([[pl.assess(name, train, f, sd).legal for sd in ss] for f in ff])
        pad = np.pad(legal.astype(float), 1)                                # so the outline closes at the box edge
        ax.contour(np.arange(ss[0] - .5, ss[-1] + .51, .5), np.arange(ff[0] - .5, ff[-1] + .51, .5), pad,
                   levels=[.5], colors=c, linewidths=2, zorder=2)
    ax.scatter(train[:, 1], train[:, 0], s=28, color="#9db8d9", ec="#5b7fa8", lw=.6, zorder=3,
               label=f"training grip ({len(train)})")
    if rejected:
        ax.scatter([r["s"] for r in rejected], [r["f"] for r in rejected], marker="x", s=30, color="#d73027",
                   zorder=4, label=f"rejected by IK/FK ({len(rejected)})")
    for i, c in enumerate(chosen):
        ax.add_patch(Circle((c["s"], c["f"]), 0.75, fc="#1a9850", ec="k", lw=1, zorder=6))
        ax.text(c["s"], c["f"], str(i), ha="center", va="center", color="white", fontsize=8.5,
                fontweight="bold", zorder=7)
    for i, c in enumerate(chosen_orange):
        ax.add_patch(Circle((c["s"], c["f"]), 0.75, fc="#e8890c", ec="k", lw=1, zorder=6))
        ax.text(c["s"], c["f"], str(c.get("id", i)), ha="center", va="center", color="white", fontsize=8.5,
                fontweight="bold", zorder=7)
    for i, c in enumerate(chosen_purple):
        ax.add_patch(Circle((c["s"], c["f"]), 0.75, fc="#7a3fd0", ec="k", lw=1, zorder=6))
        ax.text(c["s"], c["f"], str(c.get("id", i)), ha="center", va="center", color="white", fontsize=8.5,
                fontweight="bold", zorder=7)
    if len(chosen_purple):
        ax.scatter([], [], s=80, color="#7a3fd0", ec="k", label=f"purple eval point ({len(chosen_purple)}), number = id")
    ax.scatter([], [], s=80, color="#1a9850", ec="k", label=f"in-distribution eval point ({len(chosen)}), number = id")
    if len(chosen_orange):
        ax.scatter([], [], s=80, color="#e8890c", ec="k", label=f"orange eval point ({len(chosen_orange)}), number = id")
    ax.scatter([0], [0], marker="s", s=140, color="k", zorder=5)
    ax.annotate("robot base (0, 0)", (0, 0), xytext=(10, -4), textcoords="offset points", fontsize=10, fontweight="bold")
    ax.axvline(0, color=".6", ls="--", lw=1)
    ax.set_xticks(range(-22, 13, 2)); ax.set_yticks(range(0, 45, 2))
    ax.set_xlim(-22, 12); ax.set_ylim(-3, 43); ax.set_aspect("equal"); ax.grid(alpha=.35)
    ax.set_xlabel("sideways [cm]   (left -  |  right +)"); ax.set_ylabel("forward [cm]")
    ax.set_title("In-distribution evaluation positions"); ax.legend(loc="lower left", fontsize=9)
    if not table:
        fig.savefig(out, dpi=130)
        return
    # tables: id, f, s (in-distribution set, then orange set)
    tx = fig.add_axes([0.69, 0.07, 0.30, 0.86]); tx.axis("off")
    step = 0.0205

    def table(top, title, pts):
        tx.text(0, top, f"{title}\nid    forward   sideways", fontsize=9, family="monospace", fontweight="bold", va="top")
        half = (len(pts) + 1) // 2
        for col, rows in enumerate((pts[:half], pts[half:])):
            for r, c in enumerate(rows):
                k = c.get("id", col * half + r)
                tx.text(col * 0.5, top - 0.05 - r * step, f"{k:>2}   {c['f']:6.1f}   {c['s']:6.1f}", fontsize=8.5,
                        family="monospace", va="top")
        return top - 0.05 - half * step - 0.02

    nxt = table(1.0, "in-distribution set", list(chosen))
    if len(chosen_orange):
        nxt = table(nxt, "orange set", list(chosen_orange))
    if len(chosen_purple):
        table(nxt, "purple set", list(chosen_purple))
    fig.savefig(out, dpi=130)


FILES = {"indist": "eval_points.json", "orange": "eval_points_orange.json", "purple": "eval_points_purple.json"}


def _load(path):
    return json.load(open(path)) if Path(path).exists() else []


def replot_all(train, png, rejected=(), **override):
    """Redraw the combined png from the json files; `override` = {"indist"|"orange"|"purple": rows} not yet on disk."""
    sets = {k: override.get(k) if k in override else _load(HERE / "results" / f) for k, f in FILES.items()}
    train = pl.load_training(camera_for_suspect=True)   # drawing: 2 suspect FK grips placed by camera
    plot(train, sets["indist"], list(rejected), png, sets["orange"], sets["purple"])


def add_point(args, train, out, png):
    """Append (sideways, forward) to the existing json of the region if it is legal and reachable."""
    s, f = args.add
    region = None if args.region == "indist" else args.region
    ok = pl.assess(region or "indist", train, f, s)
    if not ok.legal:
        sys.exit(f"(sideways {s:g}, forward {f:g}) is not legal: {'; '.join(ok.reasons)}")
    held = set(json.load(open(HERE / "data" / "held_out_episodes.json")))
    reach = Reach(training_grips(args.repo_id, held))
    rows = _load(f"{out}.json")
    # in a hole of the training data the nearest grip is a poor IK seed: also try the joints of the closest
    # points already in the set, with more iterations
    seeds = [None] + [p["joints"] for p in sorted(rows, key=lambda p: max(abs(f - p["f"]), abs(s - p["s"])))[:3]]
    r = None
    for sd in seeds:
        r = reach.check(f, s, seed=sd, iters=100)
        if r["ok"]:
            break
    if not r["ok"]:
        sys.exit(f"(sideways {s:g}, forward {f:g}) fails IK/FK: {'; '.join(r['reasons'])}")
    near = min((max(abs(f - p["f"]), abs(s - p["s"])), p["id"]) for p in rows)
    rows.append({"id": len(rows), "f": f, "s": s, "z": r["z"], "joints": r["joints"], "fk_err_cm": r["err_cm"],
                 "max_dev_deg": r["max_dev_deg"], "nearest_cheb": pl.nearest_chebyshev(train, f, s)})
    json.dump(rows, open(f"{out}.json", "w"), indent=2)
    print(f"added {args.region} point {rows[-1]['id']}: f={f:g} s={s:g} (nearest training grip {rows[-1]['nearest_cheb']:.1f} cm, "
          f"nearest other point id {near[1]} at {near[0]:.1f} cm, FK(IK) error {r['err_cm']:.2f} cm)")
    replot_all(train, png, **{args.region: rows})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", default="szymmon/pick_marker_20261124_175335")
    ap.add_argument("--region", choices=["indist", "orange", "purple"], default="indist",
                    help="which set to sample: in-distribution (default) or the held-out orange / purple region")
    ap.add_argument("--n", type=int, help="number of positions (default 30 for indist, 20 for orange/purple)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="output prefix (default results/eval_points[_orange|_purple])")
    ap.add_argument("--add", type=float, nargs=2, metavar=("SIDEWAYS", "FORWARD"),
                    help="append one hand-picked position [cm] to the existing set of --region (3x3 rule + IK/FK checked)")
    ap.add_argument("--replot", action="store_true", help="only redraw the png from the existing json files (no resampling)")
    args = ap.parse_args()
    suffix = "" if args.region == "indist" else f"_{args.region}"
    out = args.out or str(HERE / "results" / f"eval_points{suffix}")
    png = str(HERE / "results" / "eval_points.png")
    train = pl.load_training()
    if args.replot:
        replot_all(train, png)
        print(f"wrote {png}")
        return
    if args.add:
        add_point(args, train, out, png)
        return
    n = args.n or (30 if args.region == "indist" else 20)

    held = set(json.load(open(HERE / "data" / "held_out_episodes.json")))
    grips = training_grips(args.repo_id, held)
    reach = Reach(grips)
    print(f"{len(grips)} training grips with joints, {reach.n_dropped} dropped (z > {pl.Z_MAX_CM} cm); "
          f"grip height z = plane fit, residual SD {reach.z_resid:.2f} cm")
    cells = candidates(train, None if args.region == "indist" else args.region)
    chosen, rejected, min_sep = (sample_spread if args.region == "purple" else sample)(cells, reach, n, args.seed)
    print(f"{args.region}: {len(cells)} legal cells; chose {len(chosen)} of {n} with min separation {min_sep:g} cm "
          f"({len(rejected)} candidates failed IK/FK)")
    if len(chosen) < n:
        print("!! fewer positions than requested even at 1 cm separation")
    if chosen:
        print(f"FK(IK) error max {max(c['err_cm'] for c in chosen):.2f} cm; IK joints vs nearest training grip, "
              f"max deviation {max(c['max_dev_deg'] for c in chosen):.0f} deg")
    rows = [{"id": i, "f": c["f"], "s": c["s"], "z": c["z"], "joints": c["joints"], "fk_err_cm": c["err_cm"],
             "max_dev_deg": c["max_dev_deg"], "nearest_cheb": pl.nearest_chebyshev(train, c["f"], c["s"])}
            for i, c in enumerate(chosen)]
    json.dump(rows, open(f"{out}.json", "w"), indent=2)
    replot_all(train, png, rejected if args.region == "indist" else [], **{args.region: rows})
    print(f"wrote {out}.json, {png}")


if __name__ == "__main__":
    main()
