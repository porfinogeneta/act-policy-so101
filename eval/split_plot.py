#!/usr/bin/env python3
"""Plot the proposed train / held-out split on the pen-position map.
Sideways s = -y_cm (left negative). Held-out sets: middle hole and left edge.

    python split_plot.py [dataset_coverage.csv] [--out split.png]
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
MIDDLE = dict(s=(-4, 4), f=(22, 34))     # sideways range, forward range [cm]
LEFT = dict(s=(-20, -14), f=(0, 60))     # all forward distances


def group(s, f):
    if MIDDLE["s"][0] <= s <= MIDDLE["s"][1] and MIDDLE["f"][0] <= f <= MIDDLE["f"][1]:
        return "middle"
    if LEFT["s"][0] <= s <= LEFT["s"][1] and LEFT["f"][0] <= f <= LEFT["f"][1]:
        return "left"
    return "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=str(HERE / "data" / "dataset_coverage.csv"))
    ap.add_argument("--out", default=str(HERE / "data" / "split.png"))
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.csv)))
    pts = {"train": [], "middle": [], "left": [], "cam": [], "unknown": []}
    cam_pos = {"train": [], "middle": [], "left": []}   # outliers placed by camera XY, drawn as diamonds
    for r in rows:
        ep = int(r["time"].split()[-1])
        if r["status"] == "grip":
            s, f = -float(r["y_cm"]), float(r["x_cm"])
            pts[group(s, f)].append((ep, s, f))
            continue
        # outlier: the grip position is unreliable, fall back to the camera estimate(s)
        c = [(float(r[f"{k}_x"]), float(r[f"{k}_y"])) for k in ("left", "right") if r[f"{k}_x"] != ""]
        if not c:
            pts["unknown"].append((ep, 0, 0))
            continue
        f, s = sum(v[0] for v in c) / len(c), -sum(v[1] for v in c) / len(c)
        cam_pos[group(s, f)].append((ep, s, f))
        pts[group(s, f)].append((ep, s, f))   # plotted like any other episode
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.add_patch(Rectangle((MIDDLE["s"][0], MIDDLE["f"][0]), MIDDLE["s"][1] - MIDDLE["s"][0],
                           MIDDLE["f"][1] - MIDDLE["f"][0], fc="#e8890c", alpha=0.15, ec="#e8890c", lw=1.5))
    ax.add_patch(Rectangle((LEFT["s"][0], 5), LEFT["s"][1] - LEFT["s"][0], 45, fc="#7a3fd0", alpha=0.15,
                           ec="#7a3fd0", lw=1.5))
    style = {"train": ("#2a7fff", "o", "train"), "middle": ("#e8890c", "o", "held out: middle"),
             "left": ("#7a3fd0", "o", "held out: left edge")}
    for k, (c, m, lab) in style.items():
        v = pts[k]
        if v:
            ax.scatter([p[1] for p in v], [p[2] for p in v], s=60, color=c, marker=m, zorder=5,
                       edgecolor="white" if m == "o" else None, linewidth=1.2, label=f"{lab} ({len(v)})")
    ax.scatter([0], [0], marker="s", s=120, color="k", zorder=6)
    ax.annotate("robot base", (0, 0), textcoords="offset points", xytext=(8, -14))
    ax.axvline(0, color="0.55", lw=1, ls="--", zorder=1)
    ax.set_xlim(-28, 28)
    ax.set_ylim(-6, 50)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("sideways position [cm]   (left −  |  right +)")
    ax.set_ylabel("forward from base [cm]")
    ax.set_title("Train / held-out split by pen grip position")
    ax.legend(loc="lower left", fontsize=8)
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    for k in ("train", "middle", "left"):
        n = len(pts[k])
        print(f"{k}: {n} episodes ({len(cam_pos[k])} placed by camera)",
              [p[0] for p in cam_pos[k]] if cam_pos[k] else "")
    if pts["unknown"]:
        print("no position at all:", [p[0] for p in pts["unknown"]])


if __name__ == "__main__":
    main()
