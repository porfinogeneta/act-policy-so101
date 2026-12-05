#!/usr/bin/env python3
"""Draw the coverage map from coverage.csv: where the pen has been, in the robot
base frame (base at the origin, forward = up, robot's left = left of the plot).
Each pen is a dot at its center with an arrow pointing from the far end toward the cap. Rows with status 'none' are
not plotted but are counted in the title.

    python plot_coverage.py [coverage.csv] [--out coverage.png] [--bin 5]
"""
import argparse
from pathlib import Path
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"grip": "#2a7fff", "suspect": "#e02020", "both": "#2a7fff", "left_only": "#e8890c", "right_only": "#7a3fd0"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", nargs="?", default=str(Path(__file__).resolve().parent / "output" / "coverage.csv"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "output" / "coverage.png"))
    ap.add_argument("--last", type=int, help="plot only the last N rows")
    ap.add_argument("--bin", type=float, default=5.0, help="grid cell size in cm for the empty-area shading")
    args = ap.parse_args(argv)

    rows = list(csv.DictReader(open(args.csv)))
    if args.last:
        rows = rows[-args.last:]
    pts = [r for r in rows if r["status"] in COLORS and r["x_cm"] not in ("", None)]
    n_none = sum(r["status"] == "none" for r in rows)

    # Plot frame: forward = up, base at the horizontal middle, sideways position
    # s = -y so that the robot's LEFT is negative and its RIGHT positive.
    fig, ax = plt.subplots(figsize=(7, 7))
    L = 6.0   # arrow length in cm
    items = []
    for r in pts:
        x, y = float(r["x_cm"]), float(r["y_cm"])
        d = r.get("dir_deg") or ""
        # directed arrow (far end -> cap end) if known, else the undirected axis
        v = d if d not in ("", None) else r["angle_deg"]
        a = math.radians(float(v)) if v not in ("", None) else None
        items.append((r, -y, x, -L * math.sin(a) if a is not None else 0.0, L * math.cos(a) if a is not None else 0.0))   # (row, s, fwd, ds, dfwd)
    b = args.bin
    for s, f in {(math.floor(s / b), math.floor(f / b)) for _, s, f, _, _ in items}:
        ax.add_patch(plt.Rectangle((s * b, f * b), b, b, color="#cfe3ff", alpha=0.5, lw=0))
    for r, s, f, ds, df in items:
        ax.annotate("", xy=(s + ds, f + df), xytext=(s, f),
                    arrowprops=dict(arrowstyle="-|>", color=COLORS[r["status"]], lw=2.5, mutation_scale=18),
                    zorder=4, annotation_clip=False)
        ax.scatter([s], [f], s=70, color=COLORS[r["status"]], edgecolor="white", linewidth=1.5, zorder=6)
    if items:   # ring the most recent position and describe it in a corner box
        r, s, f, _, _ = items[-1]
        ax.scatter([s], [f], s=320, facecolors="none", edgecolors="black", linewidths=1.6, zorder=7)
        side = "right" if s > 0 else "left"
        ax.text(0.98, 0.98, f"latest (circled):\n{f:.1f} cm forward\n{abs(s):.1f} cm to the {side}\n"
                f"{r['status'].replace('_', ' ')}", transform=ax.transAxes, ha="right", va="top",
                fontsize=9, bbox=dict(boxstyle="round", fc="white", ec="0.7"), zorder=8)
    # frame the data symmetrically around the base so the base sits in the middle
    ss = [0.0] + [s for _, s, _, _, _ in items] + [s + ds for _, s, _, ds, _ in items]
    ff = [0.0] + [f for _, _, f, _, _ in items] + [f + df for _, _, f, _, df in items]
    half = max(max(abs(v) for v in ss) + 6, 20)
    ax.set_xlim(-half, half)
    ax.set_ylim(min(ff) - 6, max(max(ff) + 8, 25))
    ax.axvline(0, color="0.55", lw=1, ls="--", zorder=1)
    ax.scatter([0], [0], marker="s", s=120, color="k", zorder=5)
    ax.annotate("robot base", (0, 0), textcoords="offset points", xytext=(8, -14))
    ax.set_xlabel("sideways position [cm]   (left \u2212  |  right +)")
    ax.set_ylabel("forward from base [cm]")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    for k, c in COLORS.items():
        if not any(r["status"] == k for r, *_ in items):
            continue
        ax.plot([], [], color=c, lw=3, label=k.replace("_", " "))
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(f"{len(pts)} pen positions plotted" + (f", {n_none} not detected" if n_none else ""))
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    print(f"{len(pts)} positions plotted, {n_none} with no detection -> {args.out}")


if __name__ == "__main__":
    main()
