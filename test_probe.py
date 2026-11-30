import json

import numpy as np
import pytest

import probe
import probe_logic as pl

TRAIN = np.array([[f, s] for f in (40, 50) for s in (0, 10)] + [[45, 5]], dtype=float)


def _line(f, s, z=0.0):
    xyz = np.array([f, -s, z])          # x = f, y = -s
    return probe.format_line(xyz, pl.assess("indist", TRAIN, f, s))


def test_format_line_legal_and_not_legal():
    good = _line(43, 8)
    assert "LEGAL" in good and "NOT LEGAL" not in good
    bad = _line(43, 20)
    assert "NOT LEGAL" in bad and "outside the training hull" in bad


def test_format_line_shows_region_boundaries():
    line = _line(28, -3.8)              # 0.2 cm inside the orange edge
    assert "orange: inside" in line and "ON BOUNDARY" in line and "purple: outside" in line


def test_format_line_tip_high():
    assert "TIP HIGH" in _line(43, 8, z=3.5)
    assert "TIP HIGH" not in _line(43, 8, z=0.5)


def _record(**kw):
    r = {"mode": "indist", "f": 43.0, "s": 8.0}
    r.update(kw)
    return r


def test_append_probe_creates_and_increments(tmp_path):
    p = str(tmp_path / "probes.json")
    assert probe.append_probe(p, _record()) == 0
    assert probe.append_probe(p, _record()) == 1
    assert len(json.load(open(p))) == 2


def test_append_probe_refuses_corrupt_file(tmp_path):
    p = tmp_path / "probes.json"
    p.write_text('{"a": 1}')
    with pytest.raises(ValueError):
        probe.append_probe(str(p), _record())
    assert p.read_text() == '{"a": 1}'


def test_attach_photos_updates_record(tmp_path):
    p = str(tmp_path / "probes.json")
    pid = probe.append_probe(p, _record())
    before = json.load(open(p))[0]
    probe.attach_photos(p, pid, {"cam_left": "a.jpg", "cam_right": None})
    after = json.load(open(p))[0]
    assert after["photos"] == {"cam_left": "a.jpg", "cam_right": None}
    assert {k: v for k, v in after.items() if k != "photos"} == {k: v for k, v in before.items() if k != "photos"}
    with pytest.raises(KeyError):
        probe.attach_photos(p, 7, {})
