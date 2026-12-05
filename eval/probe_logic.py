"""Pure decision logic for the probe script (no hardware).

Frame: f = forward = x_cm, s = sideways = -y_cm, centimetres, robot base at the origin.
See probe_design.md.
"""
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, QhullError

SQUARE_CM = 3.0          # a training grip inside this square (side, centred on the probe) = not fresh
BOUNDARY_TOL_CM = 0.5    # |signed distance| <= this -> ON BOUNDARY
Z_MAX_CM = 2.0           # tip higher than this above the table plane: XY is flagged

# region -> ((s_min, s_max), (f_min, f_max)), edges inclusive
REGIONS = {
    "purple": ((-20.0, -14.0), (5.0, 50.0)),   # held-out left edge
    "orange": ((-4.0, 4.0), (22.0, 34.0)),     # held-out middle hole
}
MODES = ("purple", "orange", "indist")
_HERE = Path(__file__).resolve().parent


def load_training(csv_path=None, held_out_path=None, camera_for_suspect=False):
    """(N, 2) array of training grip positions, columns (f, s). Rows without a grip
    position and held-out episodes are dropped. camera_for_suspect: rows flagged "suspect" (FK tip far above the
    table) use the mean of the two camera positions instead of the FK position (used for the plot only)."""
    csv_path = Path(csv_path) if csv_path else _HERE / "data" / "dataset_coverage.csv"
    held_out_path = Path(held_out_path) if held_out_path else _HERE / "data" / "held_out_episodes.json"
    d = pd.read_csv(csv_path)
    held = set(json.load(open(held_out_path)))
    d["ep"] = d["time"].str.split().str[-1].astype(int)
    if camera_for_suspect:
        sus = d["status"].eq("suspect") & d[["left_x", "left_y", "right_x", "right_y"]].notna().all(axis=1)
        d.loc[sus, "x_cm"] = d.loc[sus, ["left_x", "right_x"]].mean(axis=1)
        d.loc[sus, "y_cm"] = d.loc[sus, ["left_y", "right_y"]].mean(axis=1)
    d = d[d["x_cm"].notna() & ~d["ep"].isin(held)]
    return np.c_[d["x_cm"].to_numpy(float), -d["y_cm"].to_numpy(float)]


def signed_distance(region, f, s):
    """(distance, nearest_edge). Positive inside (distance to the nearest edge), negative
    outside (distance to the box). Edge in {"left", "right", "near", "far"};
    left = smaller s, near = smaller f."""
    (s0, s1), (f0, f1) = REGIONS[region]
    inside_d = {"left": s - s0, "right": s1 - s, "near": f - f0, "far": f1 - f}
    if all(v >= 0 for v in inside_d.values()):
        edge = min(inside_d, key=inside_d.get)
        return float(inside_d[edge]), edge
    ds = max(s0 - s, 0.0, s - s1)
    df = max(f0 - f, 0.0, f - f1)
    if ds >= df and ds > 0:
        edge = "left" if s < s0 else "right"
    else:
        edge = "near" if f < f0 else "far"
    return -float(np.hypot(ds, df)), edge


def region_of(f, s):
    """Name of the region containing (f, s), orange first, or None."""
    for name in ("orange", "purple"):
        if signed_distance(name, f, s)[0] >= 0:
            return name
    return None


def nearest_chebyshev(train, f, s):
    return float(np.abs(np.asarray(train) - np.array([f, s])).max(axis=1).min())


@lru_cache(maxsize=4)
def _hull(key, shape):
    try:
        return Delaunay(np.frombuffer(key, dtype=float).reshape(shape))
    except QhullError:      # fewer than 3 points or all collinear: no hull
        return None


def in_hull(train, f, s):
    t = np.ascontiguousarray(train, dtype=float)
    h = _hull(t.tobytes(), t.shape)
    return h is not None and bool(h.find_simplex(np.array([f, s])) >= 0)


@dataclass
class Assessment:
    legal: bool
    reasons: list = field(default_factory=list)
    regions: dict = field(default_factory=dict)      # region -> (signed distance, nearest edge)
    on_boundary: list = field(default_factory=list)  # regions within BOUNDARY_TOL_CM of an edge
    nearest_cheb: float = float("inf")
    in_hull: bool = False


def assess(mode, train, f, s, square=SQUARE_CM):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    regions = {r: signed_distance(r, f, s) for r in REGIONS}
    on_boundary = [r for r, (d, _) in regions.items() if abs(d) <= BOUNDARY_TOL_CM]
    cheb = nearest_chebyshev(train, f, s)
    hull = in_hull(train, f, s)
    reasons = []
    if cheb <= square / 2:
        reasons.append(f"training grip inside the {square:g}x{square:g} square "
                       f"(nearest {cheb:.1f} cm)")
    if mode in ("purple", "orange") and regions[mode][0] < 0:
        reasons.append(f"outside {mode}")
    if mode == "indist":
        if not hull:
            reasons.append("outside the training hull")
        for r in REGIONS:
            if regions[r][0] >= 0:
                reasons.append(f"inside {r}")
    return Assessment(legal=not reasons, reasons=reasons, regions=regions,
                      on_boundary=on_boundary, nearest_cheb=cheb, in_hull=hull)
