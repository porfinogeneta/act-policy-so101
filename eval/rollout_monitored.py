#!/usr/bin/env python3
"""`lerobot-rollout` with the eval monitor attached (grip log only). Takes the same CLI
flags as lerobot-rollout; the monitor settings come from the EVAL_MONITOR environment variable
(JSON: point, log), which eval/run_trial.py sets. Without it this is plain lerobot-rollout."""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "helpers"))


def build_monitor(cfg):
    from gripper_position import DEFAULT_URDF, make_fk
    from probe_logic import load_training
    from rollout_monitor import RolloutMonitor
    return RolloutMonitor(make_fk(DEFAULT_URDF), load_training(), cfg["point"], cfg["log"])


def main():
    import lerobot.scripts.lerobot_rollout as lr

    cfg = json.loads(os.environ.get("EVAL_MONITOR", "null"))
    if cfg is None:
        return lr.main()
    monitor = build_monitor(cfg)

    make_strategy = lr.create_strategy

    def create_monitored(strategy_cfg):
        """Whatever strategy was asked for (base, sentry...), with the grip monitor hooked into its tick."""
        strat = make_strategy(strategy_cfg)
        telemetry, run = strat._log_telemetry, strat.run
        strat.reason = "finished"

        def log_telemetry(obs_processed, action_dict, runtime_ctx):
            monitor.update(obs_processed, action_dict)
            return telemetry(obs_processed, action_dict, runtime_ctx)

        def run_and_log(ctx):
            try:
                return run(ctx)
            except BaseException as e:           # e.g. a camera TimeoutError: say so in the log, then re-raise
                strat.reason = f"error: {type(e).__name__}: {e}"
                raise
            finally:
                monitor.finish(strat.reason)

        strat._log_telemetry, strat.run = log_telemetry, run_and_log
        return strat

    lr.create_strategy = create_monitored
    lr.main()


if __name__ == "__main__":
    main()
