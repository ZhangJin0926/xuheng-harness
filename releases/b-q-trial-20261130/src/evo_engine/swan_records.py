"""Write native SwanLab round records when a local log directory is mounted."""

import json
import logging
import os
from pathlib import Path
import subprocess
import sys


def record_round(dataset, round_index, configuration, risk_evaluated, risk_passes):
    log_dir = os.environ.get("XUHENG_SWANLAB_DIR")
    if not log_dir:
        return
    metrics = {
        "round/index": round_index,
        "decision/promoted": int(configuration["selection"] == "candidate"),
        "decision/risk_evaluated": int(risk_evaluated),
        "decision/risk_passed": int(risk_passes),
        "gateway/valid_reply": int(configuration["model_reply_valid"]),
        "train/seconds": configuration["training_seconds"],
        "train/artifact_bytes": configuration["artifact_bytes"],
        "validation/parent": configuration["parent_value"],
        "validation/candidate": configuration["candidate_value"],
        **{f"gateway/{key}": value for key, value in configuration["model_usage"].items()},
    }
    payload = {
        "log_dir": log_dir,
        "dataset": dataset,
        "round": round_index,
        "objective": configuration["objective"],
        "metrics": {key: value for key, value in metrics.items() if value is not None},
    }
    child_env = {key: value for key, value in os.environ.items()
                 if key.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "TMP", "TEMP", "TMPDIR",
                                    "HOME", "USERPROFILE", "PYTHONPATH", "PYTHONUTF8",
                                    "PYTHONDONTWRITEBYTECODE", "OMP_NUM_THREADS",
                                    "OPENBLAS_NUM_THREADS"}}
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-m", "evo_engine.swan_records"],
            input=json.dumps(payload), text=True, capture_output=True,
            timeout=15, env=child_env, check=False,
        )
        if result.returncode:
            logging.warning("SwanLab offline recording failed (exit %d)", result.returncode)
    except (OSError, subprocess.TimeoutExpired) as error:
        logging.warning("SwanLab offline recording failed (%s)", type(error).__name__)


def _main():
    import swanlab

    payload = json.load(sys.stdin)
    log_dir = Path(payload["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    settings = swanlab.Settings(
        interactive=False, mode="offline",
        probe=swanlab.Settings.Probe(hardware=False, runtime=False, requirements=False,
                                     conda=False, git=False, monitor=False),
        terminal=swanlab.Settings.Terminal(proxy_type="none"),
    )
    swanlab.init(
        project="xuheng-harness",
        experiment_name=f'{payload["dataset"]}-round-{payload["round"]:02d}',
        logdir=str(log_dir), mode="offline", settings=settings,
        config={key: payload[key] for key in ("dataset", "round", "objective")},
    )
    try:
        swanlab.log(payload["metrics"], step=payload["round"])
    finally:
        swanlab.finish()


if __name__ == "__main__":
    _main()
