"""Trace-only round journal and explicit, offline-only SwanLab writer.

No login, sync, API client, raw examples, prompts or credentials are accepted.
The integration must pass the SDK state workspace before rnd.save_state().
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import uuid

PROJECT = "zhixun"
WORKSPACE = "ZhangJin0926"
SCHEMA = "xuheng.round-record.v1"
PRIMARY = {"A": "macro_f1", "B": "rmse", "C": "rmse"}
METRICS = {"A": ("macro_f1", "accuracy"), "B": ("rmse", "mae", "near_failure_p90", "near_failure_support"),
           "C": ("rmse", "mae", "nasa_score", "near_failure_p90", "near_failure_support")}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha_file(path):
    with Path(path).open("rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest(value):
    if isinstance(value, str) and re.fullmatch(r"(?:sha256:)?[0-9a-fA-F]{64}", value):
        return value.removeprefix("sha256:").lower()
    return None


def scalar(value):
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid nonnegative recording scalar")
    return value


def token(value):
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError("Invalid token count")
    return value


def text(value, maximum=160):
    return value if isinstance(value, str) and len(value) <= maximum and not any(ord(c) < 32 for c in value) else None


def clean_metrics(values, dataset):
    values = values if isinstance(values, dict) else {}
    values = values.get("metrics", values)
    values = values if isinstance(values, dict) else {}
    return {key: scalar(values[key]) for key in METRICS[dataset] if values.get(key) is not None}


def clean_risk(risk, evaluated, passes):
    risk = risk if isinstance(risk, dict) else {}
    if type(evaluated) is not bool or type(passes) is not bool:
        raise ValueError("Risk flags must be actually measured booleans")
    result = {"evaluated": evaluated, "passes": passes}
    guard = text(risk.get("guard"), 80)
    if guard:
        result["guard"] = guard
    for key in ("support", "near_failure_limit", "parent_p90", "candidate_p90", "tolerance"):
        if risk.get(key) is not None:
            result[key] = scalar(risk[key])
    nasa = risk.get("nasa")
    if isinstance(nasa, dict):
        result["nasa"] = {key: scalar(nasa[key]) for key in ("parent", "candidate") if nasa.get(key) is not None}
        result["nasa"].update({key: bool(nasa[key]) for key in ("evaluated", "passes") if key in nasa})
    return result


def make_record(dataset, round_index, configuration, evaluated, passes, *, risk=None,
                identity=None, suite_id=None, source=None, capture_kind="runtime_host_reported",
                parent_metrics=None, candidate_metrics=None, selected_metrics=None, local_observations=None,
                selected_artifact_id=None, suite_observations=None):
    if dataset not in PRIMARY or type(round_index) is not int or not 1 <= round_index <= 10:
        raise ValueError("Expected task A/B/C and round 1..10")
    if configuration.get("selection") not in ("candidate", "parent"):
        raise ValueError("Missing actual selected decision")
    metric = configuration.get("metric", PRIMARY[dataset])
    if metric != PRIMARY[dataset]:
        raise ValueError("Unexpected primary metric")
    parent_sha = digest(configuration.get("parent_checkpoint_sha256"))
    candidate_sha = digest(configuration.get("candidate_checkpoint_sha256"))
    selected_sha = candidate_sha if configuration["selection"] == "candidate" else parent_sha
    resources = {}
    for key in ("training_seconds", "artifact_bytes", "initial_steps", "final_steps", "epochs", "learning_rate"):
        if configuration.get(key) is not None:
            resources[key] = scalar(configuration[key])
    local = local_observations if isinstance(local_observations, dict) else {}
    allowed_local = ("local_protocol_round_wall_seconds", "local_protocol_round_child_cpu_seconds",
                     "candidate_independent_prediction_wall_seconds", "candidate_independent_prediction_child_cpu_seconds",
                     "extra_parent_verification_wall_seconds", "extra_parent_verification_child_cpu_seconds")
    resources["local_test_observations"] = {key: scalar(local[key]) for key in allowed_local if local.get(key) is not None}
    suite = suite_observations if isinstance(suite_observations, dict) else {}
    resources["local_suite_observations"] = {key: scalar(suite[key]) for key in (
        "wall_seconds", "all_child_cpu_seconds", "unique_training_labels", "unique_validation_labels",
        "training_projection_row_visits", "extra_forest_training_row_uses", "gpu_seconds_used") if suite.get(key) is not None}
    usage = configuration.get("model_usage") if isinstance(configuration.get("model_usage"), dict) else {}
    reported_usage = {key: token(usage.get(key)) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    if "stub" in capture_kind:
        reported_usage = {key: None for key in reported_usage}
    record = {
        "schema": SCHEMA, "project": PROJECT, "workspace": WORKSPACE,
        "capture_kind": capture_kind, "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_execution_time": None, "suite_id": text(suite_id, 120),
        "identity": identity or {}, "source": source or {},
        "dataset": dataset, "round_index": round_index,
        "selected_artifact_id": text(selected_artifact_id),
        "comparison": {"metric": metric, "direction": "higher" if dataset == "A" else "lower",
                       "parent": scalar(configuration.get("parent_value")),
                       "candidate": scalar(configuration.get("candidate_value")),
                       "parent_metrics": clean_metrics(parent_metrics, dataset),
                       "candidate_metrics": clean_metrics(candidate_metrics, dataset),
                       "selected_metrics": clean_metrics(selected_metrics, dataset)},
        "risk": clean_risk(risk, evaluated, passes),
        "decision": {"selection": configuration["selection"],
                     "model_recommendation": configuration.get("model_recommendation") if configuration.get("model_recommendation") in ("parent", "candidate") else None,
                     "model_reply_valid": configuration.get("model_reply_valid") if type(configuration.get("model_reply_valid")) is bool else None,
                     "finish_reason": configuration.get("model_finish_reason") if configuration.get("model_finish_reason") in ("stop", "length", "content_filter", "tool_calls", "function_call") else None},
        "checkpoints": {"parent": parent_sha, "candidate": candidate_sha, "selected": selected_sha},
        "recipe": {"objective": text(configuration.get("objective"), 80), "recipe": configuration.get("recipe") if type(configuration.get("recipe")) is int else None},
        "resources": resources, "gateway_reported_tokens": reported_usage,
        "resource_boundary": "Reported local training/host observations; not platform billing or formal score",
        "cloud_run_url": None, "cloud_synced": False,
    }
    immutable = {key: value for key, value in record.items() if key != "captured_at_utc"}
    record["record_id"] = sha_text(canonical(immutable))
    return record


def runtime_identity():
    here = Path(__file__).resolve()
    entry = here.parents[2] / "contest_submission.py"
    commit = os.environ.get("XUHENG_SOURCE_COMMIT")
    return {"source_commit": commit if commit and re.fullmatch(r"[0-9a-f]{40}", commit) else None,
            "recording_helper_sha256": sha_file(here),
            "contest_submission_sha256": sha_file(entry) if entry.is_file() else None,
            "source_version_basis": "Actual runtime file hashes; commit only when explicitly provided"}


def append_journal(state, record):
    state = Path(state)
    state.mkdir(parents=True, exist_ok=True)
    journal = state / "experiment_records.jsonl"
    existing = []
    if journal.exists():
        existing = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines() if line]
    duplicates = [row for row in existing if row["dataset"] == record["dataset"] and row["round_index"] == record["round_index"]]
    if duplicates:
        if len(duplicates) != 1 or duplicates[0]["record_id"] != record["record_id"]:
            raise ValueError("Conflicting existing round journal; never replace history")
        return journal
    if existing and (record["dataset"] != existing[-1]["dataset"] or record["round_index"] <= existing[-1]["round_index"]):
        raise ValueError("Journal task/round continuity mismatch")
    with journal.open("a", encoding="utf-8") as file:
        file.write(canonical(record) + "\n")
        file.flush()
        os.fsync(file.fileno())
    return journal


def _journal_round(dataset, round_index, configuration, risk_evaluated, risk_passes, *,
                 state_dir=None, risk=None, parent_metrics=None, candidate_metrics=None,
                 selected_artifact_id=None):
    if state_dir is None:
        raise ValueError("Recording integration must pass SDK state_dir; no silent unrecorded round")
    state = Path(state_dir)
    state.mkdir(parents=True, exist_ok=True)
    context_file = state / "experiment_context.json"
    if context_file.exists():
        context = json.loads(context_file.read_text(encoding="utf-8"))
        if context.get("project") != PROJECT or context.get("workspace") != WORKSPACE:
            raise ValueError("Existing recording context has a different project/workspace")
    else:
        context = {"suite_id": "runtime-" + uuid.uuid4().hex, "project": PROJECT, "workspace": WORKSPACE}
        with context_file.open("x", encoding="utf-8") as file:
            file.write(canonical(context) + "\n")
    origin = os.environ.get("XUHENG_RECORDING_ORIGIN", "runtime_host_reported")
    if origin not in ("runtime_host_reported", "local_sdk_test_evidence_stub", "local_sdk_test_fixed_stub"):
        origin = "runtime_host_reported"
    record = make_record(dataset, round_index, configuration, risk_evaluated, risk_passes,
                         risk=risk, identity=runtime_identity(), suite_id=context["suite_id"],
                         capture_kind=origin,
                         parent_metrics=parent_metrics, candidate_metrics=candidate_metrics,
                         selected_metrics=candidate_metrics if configuration["selection"] == "candidate" else parent_metrics,
                         selected_artifact_id=selected_artifact_id)
    journal = append_journal(state, record)
    # Never interpret an arbitrary /tmp or unmounted path as an export permission.
    export_dir = os.environ.get("XUHENG_SWANLAB_DIR")
    return {"project": PROJECT, "workspace": WORKSPACE, "record_id": record["record_id"],
            "journal": journal.name, "journal_sha256": sha_file(journal),
            "native_run_status": "pending_explicit_post_run_export",
            "export_directory_declared": bool(export_dir), "cloud_synced": False,
            "boundary": "SDK state persistence is not proof that participants can download it or that cloud record requirements are met"}


class StateBudgetError(RuntimeError):
    """The mandatory existing state cannot be uploaded within the SDK limits."""


OWNED = ("experiment_context.json", "experiment_records.jsonl")


def _budget(limits):
    limits = limits if isinstance(limits, dict) else {}
    def bounded(key, default):
        value = limits.get(key, default)
        if type(value) is not int or value < 0:
            raise StateBudgetError("Invalid state limit")
        return min(default, value)
    return {"bytes": min(bounded("state_bytes", 512 * 1024 * 1024),
                         bounded("state_upload_bytes_per_round", 512 * 1024 * 1024)),
            "files": min(bounded("state_files", 64), bounded("state_file_count", 64))}


def state_usage(state, limits):
    root = Path(state)
    if root.is_symlink() or not root.is_dir():
        raise StateBudgetError("Unsafe state directory")
    count, size = 0, 0
    for path in root.rglob("*"):
        if path.is_symlink():
            raise StateBudgetError("State symlinks are not allowed")
        if path.is_file():
            count += 1
            size += path.stat().st_size
        elif not path.is_dir():
            raise StateBudgetError("Unsupported state entry")
    budget = _budget(limits)
    return {"files": count, "bytes": size, "file_limit": budget["files"],
            "byte_limit": budget["bytes"], "within_limits": count <= budget["files"] and size <= budget["bytes"]}


def _write_atomic(path, data):
    temporary = path.with_name("." + path.name + ".pending")
    created = False
    try:
        with temporary.open("xb") as file:
            created = True
            file.write(data); file.flush(); os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if created and temporary.exists(): temporary.unlink()


def _native_round(record, directory, state):
    root = Path(directory)
    if not root.is_absolute() or root.is_symlink():
        return {"status": "failed_invalid_directory", "cloud_synced": False}
    if root.resolve().is_relative_to(state.resolve()) or state.resolve().is_relative_to(root.resolve()):
        return {"status": "failed_overlaps_state", "cloud_synced": False}
    name = record["suite_id"] + "-" + record["dataset"] + "-round-" + str(record["round_index"]).zfill(2) + "-" + record["record_id"][:12]
    output = root / name
    try:
        if output.is_symlink():
            return {"status": "failed_invalid_directory", "cloud_synced": False}
        root.mkdir(parents=True, exist_ok=True)
        if output.exists():
            # Do not start a second SDK run for the same completed record.
            old = json.loads((output / "native_export_receipt.json").read_text("utf-8"))
            native = Path(old["file"])
            if not native.resolve().is_relative_to(output.resolve()) or sha_file(native) != old["file_sha256"]:
                raise ValueError("Existing native receipt mismatch")
            return {"status": "written", "run_directory_relative": str(Path(old["run_directory"]).relative_to(root)),
                    "native_file_sha256": old["file_sha256"], "cloud_synced": False}
        with tempfile.TemporaryDirectory(prefix="round-record-export-") as temporary:
            payload = Path(temporary) / "record.json"
            payload.write_text(canonical([record]), "utf-8")
            keys = ("PATH", "SYSTEMROOT", "WINDIR", "TMP", "TEMP", "TMPDIR", "PYTHONPATH", "PYTHONUTF8",
                    "PYTHONDONTWRITEBYTECODE", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            env = {key: os.environ[key] for key in keys if key in os.environ}
            env.update(SWANLAB_ROOT=str(output / ".isolated-sdk-root"), SWANLAB_MODE="offline", PYTHONDONTWRITEBYTECODE="1")
            child = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--emit-native", str(payload), str(output)],
                                   capture_output=True, text=True, encoding="utf-8", timeout=15, env=env)
            if child.returncode:
                return {"status": "failed_sdk_worker", "exit_code": child.returncode, "cloud_synced": False}
        receipt = json.loads((output / "native_export_receipt.json").read_text("utf-8"))
        return {"status": "written", "run_directory_relative": str(Path(receipt["run_directory"]).relative_to(root)),
                "native_file_sha256": receipt["file_sha256"], "cloud_synced": False}
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
        return {"status": "failed_" + type(error).__name__, "cloud_synced": False}


def record_round(dataset, round_index, configuration, risk_evaluated, risk_passes, *,
                 state_dir, limits, risk=None, parent_metrics=None, candidate_metrics=None,
                 selected_artifact_id=None):
    """Best-effort trace with hard state checks; never change a model decision.

    A native SDK run is produced only for an explicitly supplied directory.
    Failure of optional tracing is surfaced, without promoting or changing gates.
    An already oversized/unsafe mandatory state remains a hard SDK failure.
    """
    start = time.perf_counter()
    state = Path(state_dir)
    before = state_usage(state, limits)
    if not before["within_limits"]:
        raise StateBudgetError("Existing mandatory state exceeds upload limits")
    receipt = {"project": PROJECT, "workspace": WORKSPACE, "journal_status": "unavailable",
               "native": {"status": "not_requested", "cloud_synced": False}, "cloud_synced": False,
               "finish_confirmation": "pending_host_finish", "selection_unchanged_by_recording": True}
    # Only the two small, owned trace files are staged, never checkpoints or arbitrary state data.
    original = {}
    try:
        for name in OWNED:
            path = state / name
            if path.exists():
                if not path.is_file() or path.stat().st_size > 128 * 1024:
                    raise ValueError("Owned trace exceeds bounded staging size")
                original[name] = path.read_bytes()
        with tempfile.TemporaryDirectory(prefix="round-record-stage-") as temporary:
            scratch = Path(temporary)
            for name, data in original.items(): (scratch / name).write_bytes(data)
            prepared = _journal_round(dataset, round_index, configuration, risk_evaluated, risk_passes,
                state_dir=scratch, risk=risk, parent_metrics=parent_metrics, candidate_metrics=candidate_metrics,
                selected_artifact_id=selected_artifact_id)
            rows = [json.loads(line) for line in (scratch / OWNED[1]).read_text("utf-8").splitlines()]
            record = next(row for row in rows if row["record_id"] == prepared["record_id"])
            staged = {name: (scratch / name).read_bytes() for name in OWNED}
            projected = {"files": before["files"] - len(original) + len(staged),
                         "bytes": before["bytes"] - sum(map(len, original.values())) + sum(map(len, staged.values()))}
            fits = projected["files"] <= before["file_limit"] and projected["bytes"] <= before["byte_limit"]
            receipt.update(record_id=record["record_id"], local_experiment_id=record["suite_id"],
                source_version=record["identity"], recorded_rounds=[row["round_index"] for row in rows],
                coverage_complete_through_current=[row["round_index"] for row in rows] == list(range(1, round_index + 1)))
            if fits:
                try:
                    for name, data in staged.items(): _write_atomic(state / name, data)
                except OSError:
                    for name in OWNED:
                        if name in original: _write_atomic(state / name, original[name])
                        elif (state / name).exists(): (state / name).unlink()
                    raise
                receipt.update(journal_status="saved", journal=OWNED[1], journal_sha256=sha_file(state / OWNED[1]))
            else:
                receipt["journal_status"] = "skipped_state_budget"
                receipt["coverage_complete_through_current"] = False
            native_dir = os.environ.get("XUHENG_SWANLAB_DIR")
            if native_dir: receipt["native"] = _native_round(record, native_dir, state)
    except (OSError, ValueError, TypeError, OverflowError, KeyError, StopIteration) as error:
        receipt["journal_status"] = "failed_" + type(error).__name__
        receipt["coverage_complete_through_current"] = False
    after = state_usage(state, limits)
    if not after["within_limits"]:
        raise StateBudgetError("State exceeds upload limits after recording")
    receipt.update(state_usage=after, recording_wall_seconds=time.perf_counter() - start)
    return receipt


def flat_metrics(record):
    if record["capture_kind"] == "posthoc_platform_report_transcription":
        return record["numeric_metrics"]
    result = {"round/index": record["round_index"],
              "decision/promoted": int(record["decision"]["selection"] == "candidate"),
              "decision/risk_evaluated": int(record["risk"]["evaluated"]),
              "decision/risk_passed": int(record["risk"]["passes"]),
              }
    if record["decision"]["model_reply_valid"] is not None:
        result["gateway/valid_reply"] = int(record["decision"]["model_reply_valid"])
    for key in ("parent", "candidate"):
        if record["comparison"][key] is not None:
            result["validation/" + key] = record["comparison"][key]
    for group in ("parent_metrics", "candidate_metrics", "selected_metrics"):
        result.update({group + "/" + key: value for key, value in record["comparison"][group].items()})
    for key in ("training_seconds", "artifact_bytes", "initial_steps", "final_steps", "epochs", "learning_rate"):
        if key in record["resources"]:
            result["train/" + key] = record["resources"][key]
    for key, value in record["resources"]["local_test_observations"].items():
        result["local_test/" + key] = value
    for key, value in record["resources"]["local_suite_observations"].items():
        result["local_suite/" + key] = value
    for key in ("support", "near_failure_limit", "parent_p90", "candidate_p90"):
        if key in record["risk"]:
            result["risk/" + key] = record["risk"][key]
    for key, value in record["gateway_reported_tokens"].items():
        if value is not None:
            result["gateway/host_reported_" + key] = value
    return result


def emit_native(records, output_dir):
    """Actual SwanLab SDK offline export, called only in a clean, no-network worker."""
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError("Use a fresh native export directory")
    output_dir.mkdir(parents=True)
    # Isolate SDK global files from the user's real credential/config directory.
    os.environ["SWANLAB_ROOT"] = str(output_dir / ".isolated-sdk-root")
    os.environ["SWANLAB_MODE"] = "offline"
    import swanlab
    first = records[0]
    if any(row["project"] != PROJECT or row["workspace"] != WORKSPACE or row["dataset"] != first["dataset"] for row in records):
        raise ValueError("Native export group must have one task and the intended project")
    steps = [row["round_index"] for row in records]
    if steps != sorted(set(steps)):
        raise ValueError("Duplicate/out-of-order native export steps")
    config = {"capture_kind": first["capture_kind"], "suite_id": first["suite_id"],
              "dataset": first["dataset"], "source_commit": first["identity"].get("source_commit"),
              "source_zip_sha256": first["identity"].get("source_zip_sha256"),
              "image_tar_sha256": first["identity"].get("image_tar_sha256"),
              "source_report_sha256": first["source"].get("report_sha256"),
              "source_report_relative": first["source"].get("report_relative"),
              "round_record_ids": [row["record_id"] for row in records],
              "round_trace": [{"round": row["round_index"],
                               "captured_at_utc": row.get("captured_at_utc"),
                               "source": row.get("source"),
                               "checkpoints": row.get("checkpoints"),
                               "selected_artifact_id": row.get("selected_artifact_id"),
                               "decision": row.get("decision"),
                               "recipe": row.get("recipe"),
                               "platform_query": row.get("platform_query")}
                              for row in records],
              "source_identity": first["identity"],
              "coverage": {"rounds": steps, "complete_1_to_10": steps == list(range(1, 11))},
              "original_execution_time": "unknown", "imported_at_utc": datetime.now(timezone.utc).isoformat(),
              "not_a_real_platform_or_model_call": "stub" in first["capture_kind"],
              "formal_score": "not_included", "cloud_run_url": "not_synced",
              "privacy": "aggregate metrics and hashes only; probes and terminal capture disabled"}
    settings = swanlab.Settings(interactive=False, mode="offline",
        probe=swanlab.Settings.Probe(hardware=False, runtime=False, requirements=False, conda=False, git=False, monitor=False),
        terminal=swanlab.Settings.Terminal(proxy_type="none"))
    experiment_name = first["suite_id"] + "-" + first["dataset"]
    if len(records) == 1:
        experiment_name += "-round-" + str(first["round_index"]).zfill(2)
        version = first["identity"].get("contest_submission_sha256")
        if version: experiment_name += "-src-" + version[:8]
    swanlab.init(project=PROJECT, workspace=WORKSPACE,
                 experiment_name=experiment_name,
                 description=("Posthoc transcription of disclosed public round aggregates only; no hidden metrics; not contemporaneous training logging"
                              if first["capture_kind"] == "posthoc_platform_report_transcription" else
                              "Posthoc import of archived local verification; not contemporaneous cloud logging"
                              if first["capture_kind"].startswith("posthoc") else "Export of preserved runtime journal"),
                 group=first["suite_id"], tags=[first["capture_kind"], "task-" + first["dataset"]],
                 config=config, logdir=str(output_dir), mode="offline", settings=settings)
    try:
        for record in records:
            swanlab.log(flat_metrics(record), step=record["round_index"])
    finally:
        swanlab.finish()
    files = list(output_dir.glob("run-*/*.swanlab"))
    if len(files) != 1:
        raise ValueError("Native SDK did not produce exactly one run-*/*.swanlab")
    return {"run_directory": str(files[0].parent), "file": str(files[0]),
            "file_sha256": sha_file(files[0]), "project": PROJECT, "workspace": WORKSPACE,
            "rounds": steps, "cloud_synced": False}


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--emit-native":
        raise SystemExit("Usage: swan_records.py --emit-native RECORDS.json NEW_OUTPUT_DIRECTORY")
    payload = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    result = emit_native(payload, sys.argv[3])
    (Path(sys.argv[3]) / "native_export_receipt.json").write_text(canonical(result) + "\n", encoding="utf-8")
