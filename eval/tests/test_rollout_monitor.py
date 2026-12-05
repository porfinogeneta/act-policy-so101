import json

import numpy as np

import rollout_monitor as rm

ARM = rm.ARM_JOINTS


class FakeKin:
    """FK stub: forward = joint 0 [deg] / 100 m, sideways = -joint 1 / 100 m (so f = q0 cm, y = q1 cm)."""

    def forward_kinematics(self, q):
        T = np.eye(4)
        T[:3, 3] = [q[0] / 100, q[1] / 100, -0.02]
        return T


TRAIN = np.array([[20.0, 0.0], [25.0, 5.0]])          # (f, s) cm


def obs(q5, grip):
    d = {f"{j}.pos": float(v) for j, v in zip(ARM, q5)}
    d["gripper.pos"] = float(grip)
    return d


def make(tmp_path, **kw):
    return rm.RolloutMonitor(FakeKin(), TRAIN, {"id": 7, "f": 20.0, "s": -1.0},
                             tmp_path / "log.json", **kw)


def test_grip_is_logged_once_with_distance_to_nearest_training_grip(tmp_path, capsys):
    m = make(tmp_path)
    q = np.array([22.0, -3.0, 0, 0, 0])             # FK: f=22, y=-3 -> s=+3
    for _ in range(5):                              # jaws open, command open
        m.update(obs(q, 30), {"gripper.pos": 30})
    for _ in range(20):                             # closed on the marker: state stays > command + 3
        m.update(obs(q, 12), {"gripper.pos": 1})
    g = m.grip
    assert (g["grip_f"], g["grip_s"]) == (22.0, 3.0)
    assert np.isclose(g["nearest_euclid_cm"], np.hypot(2, 3)) and g["nearest_chebyshev_cm"] == 3.0
    assert (g["nearest_train_f"], g["nearest_train_s"]) == (20.0, 0.0)
    assert g["fresh"] is True                       # chebyshev 3.0 > 1.5
    assert np.isclose(g["offset_from_target_cm"], np.hypot(2, 4))
    out = capsys.readouterr().out
    assert out.count("GRIP") == 1 and "point 7" in out


def test_no_grip_when_gripper_follows_the_command(tmp_path):
    m = make(tmp_path)
    for _ in range(50):
        m.update(obs([22, -3, 0, 0, 0], 1.5), {"gripper.pos": 1})
    assert m.grip is None


def test_short_gap_below_hold_time_is_not_a_grip(tmp_path):
    m = make(tmp_path)
    q = [22, -3, 0, 0, 0]
    for _ in range(rm.GRIP_HOLD - 1):
        m.update(obs(q, 12), {"gripper.pos": 1})
    m.update(obs(q, 1), {"gripper.pos": 1})
    for _ in range(rm.GRIP_HOLD - 1):
        m.update(obs(q, 12), {"gripper.pos": 1})
    assert m.grip is None


def test_finish_appends_a_record_per_trial(tmp_path):
    for reason in ("finished", "error"):
        m = make(tmp_path)
        m.finish(reason)
    log = json.load(open(tmp_path / "log.json"))
    assert [r["end_reason"] for r in log] == ["finished", "error"]
    assert log[0]["point"] == 7 and log[0]["grip"] is None


def test_finish_records_which_set_the_point_belongs_to(tmp_path):
    m = rm.RolloutMonitor(FakeKin(), TRAIN, {"id": 3, "set": "orange", "f": 20.0, "s": 0.0}, tmp_path / "l.json")
    m.finish("finished")
    assert json.load(open(tmp_path / "l.json"))[0]["set"] == "orange"
