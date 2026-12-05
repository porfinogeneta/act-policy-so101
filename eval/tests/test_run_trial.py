import run_trial


def test_rollout_cmd_matches_commands_md():
    cmd = run_trial.build_rollout_cmd("me/policy", "/dev/ttyX", 45, "do it", exe="lerobot-rollout")
    assert cmd[0] == "lerobot-rollout"
    assert "--robot.type=so101_follower" in cmd and "--robot.port=/dev/ttyX" in cmd
    assert "--robot.id=follower_arm" in cmd
    assert "--policy.path=me/policy" in cmd and "--task=do it" in cmd and "--duration=45" in cmd
    cams = next(c for c in cmd if c.startswith("--robot.cameras="))
    for name, idx in (("cam_left", 2), ("cam_right", 1), ("cam_gripper", 0)):
        assert f"{name}: {{type: opencv, index_or_path: {idx}, width: 640, height: 480, fps: 30}}" in cams


def test_default_runs_the_monitored_rollout_with_the_same_flags():
    cmd = run_trial.build_rollout_cmd("p", "port")
    assert cmd[0] == run_trial.sys.executable and cmd[1].endswith("rollout_monitored.py")
    assert "--policy.path=p" in cmd[2:] and "--robot.port=port" in cmd[2:]


class _FakeKeys:
    """pressed() returns the scripted values one by one (None = nothing pressed)."""

    def __init__(self, seq):
        self.seq, self.calls = list(seq), 0

    def pressed(self):
        self.calls += 1
        return self.seq.pop(0) if self.seq else None


def test_wait_for_does_not_return_while_no_key_is_pressed(monkeypatch):
    monkeypatch.setattr(run_trial.time, "sleep", lambda s: None)
    keys = _FakeKeys([None, None, None, "x", None, "H"])        # wrong key and nothing must not count
    assert run_trial.wait_for(keys, "h", "prompt") == "h"
    assert keys.calls == 6


def test_wait_for_accepts_any_allowed_key(monkeypatch):
    monkeypatch.setattr(run_trial.time, "sleep", lambda s: None)
    assert run_trial.wait_for(_FakeKeys([None, "q"]), "eq", "prompt") == "q"



CHILD = ("import signal,sys,time\\n"
         "stop=[]\\n"
         "signal.signal(signal.SIGINT, lambda *a: stop.append(1))\\n"
         "print('hello', flush=True)\\n"
         "while not stop: time.sleep(0.05)\\n"
         "print('bye: stopped cleanly', flush=True)\\n")


def test_c_stops_the_rollout_gracefully_and_dumps_the_logs(tmp_path, capsys):
    log = tmp_path / "logs" / "rollout.log"
    keys = _FakeKeys([None, None, "x", "c"])                 # x is ignored, c stops
    rc = run_trial.run_rollout([run_trial.sys.executable, "-c", CHILD.replace("\\n", "\n")],
                               {}, log, keys)
    out = capsys.readouterr().out
    assert rc == 0                                            # the child shut down by itself after SIGINT
    assert "hello" in out and "bye: stopped cleanly" in out   # live output is still shown
    text = log.read_text()
    assert "hello" in text and "bye: stopped cleanly" in text


def test_rollout_ending_by_itself_needs_no_key(tmp_path):
    log = tmp_path / "rollout.log"
    rc = run_trial.run_rollout([run_trial.sys.executable, "-c", "print('done')"], {}, log, _FakeKeys([]))
    assert rc == 0 and "done" in log.read_text()


def test_recording_uses_sentry_with_a_private_dataset():
    cmd = run_trial.build_rollout_cmd("p", "port", dataset_repo="me/eval_ds")
    assert "--strategy.type=sentry" in cmd and "--dataset.repo_id=me/eval_ds" in cmd
    assert "--dataset.private=true" in cmd
    assert "--dataset.no_stamp=true" in cmd          # one dataset for all trials, not one per run
    assert "--resume=true" not in cmd


def test_existing_local_dataset_is_resumed_not_recreated():
    cmd = run_trial.build_rollout_cmd("p", "port", dataset_repo="me/eval_ds", resume=True)
    assert "--resume=true" in cmd


def test_without_a_dataset_nothing_is_recorded_or_uploaded():
    cmd = run_trial.build_rollout_cmd("p", "port")
    assert not any(c.startswith(("--strategy", "--dataset", "--resume")) for c in cmd)


def test_both_point_sets_exist_and_orange_points_are_inside_the_orange_region():
    import json
    import probe_logic as pl
    for name, fname in run_trial.POINT_SETS.items():
        pts = json.load(open(run_trial.HERE / "results" / fname))
        assert [p["id"] for p in pts] == list(range(len(pts)))
        if name in ("orange", "purple"):
            assert len(pts) >= (10 if name == "purple" else 20)   # purple: only ~127 reachable cells
            train = pl.load_training()
            assert all(pl.assess(name, train, p["f"], p["s"]).legal for p in pts)   # inside + 3x3 rule


def test_rollout_never_uploads_by_itself_the_script_asks_at_the_end():
    cmd = run_trial.build_rollout_cmd("p", "port", dataset_repo="me/rollout_ds")
    assert "--dataset.push_to_hub=false" in cmd and "--dataset.push_to_hub=true" not in cmd


def test_offer_upload_pushes_only_after_a_yes(capsys):
    pushed = []
    for answer, expect in (("y", True), ("Y ", True), ("n", False), ("", False), ("tak", False)):
        pushed.clear()
        done = run_trial.offer_upload("me/rollout_ds", ask=lambda prompt, a=answer: a, push=pushed.append)
        assert done is expect and pushed == (["me/rollout_ds"] if expect else [])


def test_offer_upload_survives_ctrl_c_and_failed_push(capsys):
    def interrupted(prompt):
        raise KeyboardInterrupt
    assert run_trial.offer_upload("me/ds", ask=interrupted, push=lambda r: None) is False

    def broken(repo):
        raise RuntimeError("no network")
    assert run_trial.offer_upload("me/ds", ask=lambda p: "y", push=broken) is False     # reports, does not crash
    assert "no network" in capsys.readouterr().out
