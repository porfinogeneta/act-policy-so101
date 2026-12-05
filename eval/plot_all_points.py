#!/usr/bin/env python3
"""All episodes of the dataset on one map: grip position (FK at the moment the gripper
closed on the pen) and the pen angle from the cameras, from data/dataset_coverage.csv.
Episodes without a detected grip (status 'none') are drawn at the camera-based position
(mean of left/right) as hollow markers, so every episode is on the plot.

    python plot_all_points.py [--csv data/dataset_coverage.csv] [--out data/all_points.png]
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
L = 4.0  # arrow length, cm


def fnum(v):
    return float(v) if v not in ("", None) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(HERE / "data" / "dataset_coverage.csv"))
    ap.add_argument("--out", default=str(HERE / "data" / "all_points.png"))
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(9, 9))
    counts = {"grip": 0, "suspect": 0, "none": 0, "no position": 0}
    for r in csv.DictReader(open(args.csv)):
        ep = int(r["time"].split()[-1])
        x, y = fnum(r["x_cm"]), fnum(r["y_cm"])
        status = r["status"]
        if x is None:   # no grip frame: fall back to the cameras
            xs = [fnum(r[k]) for k in ("left_x", "right_x") if fnum(r[k]) is not None]
            ys = [fnum(r[k]) for k in ("left_y", "right_y") if fnum(r[k]) is not None]
            if not xs:
                counts["no position"] += 1
                continue
            x, y = sum(xs) / len(xs), sum(ys) / len(ys)
        counts[status] += 1
        color = {"grip": "#2a7fff", "suspect": "#2a7fff", "none": "#2a7fff"}[status]
        s, f = -y, x   # forward = up, robot's left = negative
        v = fnum(r["dir_deg"]) if r["dir_deg"] else fnum(r["angle_deg"])
        if v is not None:
            a = math.radians(v)
            ax.annotate("", xy=(s - L * math.sin(a), f + L * math.cos(a)), xytext=(s, f),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, mutation_scale=12), zorder=4)
        hollow = False
        ax.scatter([s], [f], s=45, facecolors="white" if hollow else color, edgecolors=color if hollow else "white",
                   linewidth=1.5 if hollow else 1.0, zorder=6)
        ax.annotate(str(ep), (s, f), textcoords="offset points", xytext=(4, 4), fontsize=6, color="0.35")

    ax.scatter([0], [0], marker="s", s=100, color="k", zorder=5)
    ax.annotate("robot base", (0, 0), textcoords="offset points", xytext=(8, -14))
    ax.axvline(0, color="0.55", lw=1, ls="--")
    ax.set_xlim(-30, 20)
    ax.set_ylim(-3, 45)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("sideways [cm]   (left −  |  right +)")
    ax.set_ylabel("forward from base [cm]")
    for label, c in (("grip", "#2a7fff"),):
        ax.plot([], [], color=c, lw=3, label=label)
    ax.legend(loc="lower left", fontsize=8)
    n = counts["grip"] + counts["suspect"] + counts["none"]
    ax.set_title(f"{n} episodes: grip position + pen angle (arrow: far end → cap)")
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    print(counts, "->", args.out)


if __name__ == "__main__":
    main()
