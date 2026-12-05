import json
from pathlib import Path

import numpy as np
import pytest

import go_to_points as G

RESULTS = Path(__file__).resolve().parent.parent / "results"
POINTS = RESULTS / "eval_points.json"
ORANGE_POINTS = RESULTS / "eval_points_orange.json"
PURPLE_POINTS = RESULTS / "eval_points_purple.json"
# Real rest pose reported from the robot: shoulder_lift and elbow are beyond the margin-reduced limits.
HOME = np.array([-10.0, -100.0, 97.0, 45.0, 1.0])


@pytest.fixture(scope="module")
def kin_lim():
    return G.make_fk(G.DEFAULT_URDF), G.lim_from_urdf()


def test_home_pose_really_is_outside_the_margin_limits(kin_lim):
    _, lim = kin_lim
    assert np.any(HOME < lim[0]) or np.any(HOME > lim[1])     # the premise of the next test


@pytest.mark.parametrize("points_file", [POINTS, ORANGE_POINTS, PURPLE_POINTS], ids=["indist", "orange", "purple"])
def test_every_point_can_be_planned_from_the_real_home_pose(kin_lim, points_file):
    kin, lim = kin_lim
    failures = []
    for p in json.load(open(points_file)):
        t = G.solve_target(kin, lim, p)
        try:
            G.plan(kin, HOME, t["q"], lim)
        except ValueError as e:
            failures.append((p["id"], str(e)))
    assert failures == []


def test_hover_pose_over_the_target_still_uses_the_plain_limits(kin_lim):
    kin, lim = kin_lim
    tight = (lim[0] + 60, lim[1] - 60)           # absurdly tight: the target hover pose cannot fit
    t = G.solve_target(kin, lim, json.load(open(POINTS))[0])
    with pytest.raises(ValueError):
        G.plan(kin, HOME, t["q"], tight)
