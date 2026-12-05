#!/usr/bin/env python3
"""Success-rate table as an image: python plot_success_table.py [--out results/success_table.png]"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROWS = (("In-distribution", 28, 30, "#1a9850"), ("Orange (interpolation)", 17, 20, "#e8890c"),
        ("Purple (out of dist)", 0, 10, "#7a3fd0"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results" / "success_table.png"))
    args = ap.parse_args()
    cells = [[n, f"{k} / {t}", f"{100 * k / t:.1f}%"] for n, k, t, _ in ROWS]
    fig, ax = plt.subplots(figsize=(7, 2.1))
    ax.axis("off")
    tb = ax.table(cellText=cells, colLabels=["Evaluation set", "Successes", "Success rate"],
                  cellLoc="center", loc="center", colWidths=[.50, .25, .25])
    tb.auto_set_font_size(False)
    tb.set_fontsize(12)
    tb.scale(1, 1.9)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_facecolor("#2b2b2b"); cell.get_text().set_color("white"); cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("white")
            if c == 0:
                cell.get_text().set_color(ROWS[r - 1][3]); cell.get_text().set_fontweight("bold")
                cell.get_text().set_ha("left"); cell.PAD = .06
    fig.savefig(args.out, dpi=200, bbox_inches="tight", facecolor="white")
    print(cells, "->", args.out)


if __name__ == "__main__":
    main()
