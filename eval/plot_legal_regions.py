#!/usr/bin/env python3
"""Map of the legal eval positions (3x3 cm rule, 0.5 cm grid) with all the eval points on top.

    python plot_legal_regions.py [--square 3] [--out results/legal_regions_3x3.png]

Cells: green = legal in-distribution, orange / purple = legal inside the held-out region,
grey = rejected only because a training grip is inside the square. Circles = our eval points
(numbers = ids, colour = set), blue dots = training grips.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

import probe_logic as pl  # noqa: E402

HERE = Path(__file__).resolve().parent
CELL = 0.5
SETS = (("indist", "eval_points.json", "#1a9850", "in-distribution"),
        ("orange", "eval_points_orange.json", "#e8890c", "orange"),
        ("purple", "eval_points_purple.json", "#7a3fd0", "purple"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--square", type=float, default=3.0)
    ap.add_argument("--out", default=str(HERE / "results" / "legal_regions_3x3.png"))
    args = ap.parse_args()

    train = pl.load_training(camera_for_suspect=True)
    cells = {"indist": [], "orange": [], "purple": [], "rejected": []}
    for f in np.arange(-3, 51, CELL):
        for s in np.arange(-24, 16, CELL):
            mode = next((m for m in ("orange", "purple") if pl.signed_distance(m, f, s)[0] >= 0), "indist")
            a = pl.assess(mode, train, f, s, square=args.square)
            if a.legal:
                cells[mode].append((s, f))
            elif a.nearest_cheb <= args.square / 2 and (mode != "indist" or a.in_hull):
                cells["rejected"].append((s, f))

    fig, ax = plt.subplots(figsize=(8, 10))
    style = {"rejected": ("#d9d9d9", 1.0, "rejected (training grip in the square)"),
             "indist": ("#1a9850", .75, "legal: in-distribution"),
             "orange": ("#e8890c", .75, "legal: orange"),
             "purple": ("#7a3fd0", .75, "legal: purple")}
    for k in ("rejected", "indist", "orange", "purple"):
        c, alpha, label = style[k]
        for s, f in cells[k]:
            ax.add_patch(Rectangle((s - CELL / 2, f - CELL / 2), CELL, CELL, fc=c, alpha=alpha, ec="none", zorder=1))
        ax.add_patch(Rectangle((0, 0), 0, 0, fc=c, alpha=alpha, label=f"{label} ({len(cells[k])})"))
    ax.scatter(train[:, 1], train[:, 0], s=22, color="#2a7fff", ec="white", lw=.6, zorder=3, label=f"training ({len(train)})")

    n = 0
    for _, fname, color, name in SETS:
        pts = json.load(open(HERE / "results" / fname))
        n += len(pts)
        for p in pts:
            ax.add_patch(Circle((p["s"], p["f"]), 0.75, fc=color, ec="k", lw=1, zorder=6))
            ax.text(p["s"], p["f"], str(p["id"]), ha="center", va="center", color="white", fontsize=7.5,
                    fontweight="bold", zorder=7)
        ax.scatter([], [], s=80, color=color, ec="k", label=f"eval point: {name} ({len(pts)}), number = id")

    ax.axvline(0, color=".6", ls="--", lw=1)
    ax.scatter([0], [0], marker="s", s=100, color="k", zorder=5)
    ax.set_xlim(-24, 16); ax.set_ylim(-4, 52); ax.set_aspect("equal"); ax.grid(alpha=.3)
    ax.set_xlabel("sideways [cm]  (left -  |  right +)"); ax.set_ylabel("forward [cm]")
    ax.set_title(f"Legal positions {args.square:g}x{args.square:g} cm rule, {CELL:g}x{CELL:g} cm grid")
    ax.add_patch(Rectangle((0, 0), 0, 0, fc="none", ec="k", lw=.8, label=f"1 cell = {CELL:g}x{CELL:g} cm"))
    ax.legend(loc="upper right", fontsize=7.5)
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    print({k: len(v) for k, v in cells.items()}, "->", args.out)


if __name__ == "__main__":
    main()
