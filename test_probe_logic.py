import numpy as np
import pytest

import probe_logic as pl


def test_signed_distance_inside_outside_edge():
    assert pl.signed_distance("orange", 28, 0)[0] == pytest.approx(4.0)
    assert pl.signed_distance("orange", 28, -4)[0] == pytest.approx(0.0)
    d, edge = pl.signed_distance("orange", 28, -6)
    assert d == pytest.approx(-2.0) and edge == "left"
    d, edge = pl.signed_distance("orange", 40, 0)
    assert d == pytest.approx(-6.0) and edge == "far"


def test_square_empty_uses_chebyshev():
    train = np.array([[30.0, 0.0]])
    a = pl.assess("indist", train, 30, 1.4)
    assert not a.legal
    assert pl.nearest_chebyshev(train, 30, 1.6) == pytest.approx(1.6)
    assert not pl.assess("indist", train, 31.4, 1.4).legal   # Chebyshev, not Euclidean


def test_purple_mode_outside_region_is_illegal():
    train = np.array([[20.0, 10.0]])
    a = pl.assess("purple", train, 30, 0)
    assert a.legal is False
    assert any("outside purple" in r for r in a.reasons)


def test_orange_mode_legal_inside_empty_square():
    train = np.array([[20.0, 10.0]])
    a = pl.assess("orange", train, 28, 0)
    assert a.legal and a.reasons == []


def _grid_train():
    # square of training points, 10 x 10 cm, away from both regions
    return np.array([[f, s] for f in (40, 50) for s in (0, 10)] + [[45, 5]], dtype=float)


def test_indist_requires_hull_and_not_in_regions():
    train = _grid_train()
    assert pl.assess("indist", train, 43, 8).legal
    a = pl.assess("indist", train, 43, 20)
    assert not a.legal and any("outside the training hull" in r for r in a.reasons)
    train2 = np.array([[22, -8], [22, 8], [34, -8], [34, 8], [40, 0]], dtype=float)
    a = pl.assess("indist", train2, 28, 0)
    assert not a.legal and any("inside orange" in r for r in a.reasons)


def test_on_boundary_flag():
    train = np.array([[20.0, 10.0]])
    assert "orange" in pl.assess("orange", train, 28, -4.3).on_boundary
    assert "orange" in pl.assess("orange", train, 28, -3.8).on_boundary
    assert "orange" not in pl.assess("orange", train, 28, -3.0).on_boundary


def test_regression_real_counts():
    train = pl.load_training()
    assert len(train) == 54
    counts = {"indist": 0, "orange": 0, "purple": 0}
    for f in np.arange(5, 50, 0.5):
        for s in np.arange(-20, 10, 0.5):
            if pl.region_of(f, s) == "orange":
                mode = "orange"
            elif pl.region_of(f, s) == "purple":
                mode = "purple"
            elif pl.in_hull(train, f, s):
                mode = "indist"
            else:
                continue
            if pl.assess(mode, train, f, s).legal:
                counts[mode] += 1
    assert counts == {"indist": 278, "orange": 294, "purple": 1148}
