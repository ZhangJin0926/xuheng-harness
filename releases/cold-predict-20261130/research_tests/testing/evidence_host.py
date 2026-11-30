"""Run the team's SDK entry through a local JSONL host with real public baselines."""

import argparse
import base64
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
from queue import Queue
import runpy
import shutil
import subprocess
import sys
import tempfile
from threading import Thread
from time import perf_counter

import numpy as np


INSTALLED = os.environ.get("VERIFY_INSTALLED_HARNESS") == "1"
ENGINE = Path("/app") if INSTALLED else Path(os.environ.get("TEST_HARNESS_SOURCE", str(Path(__file__).resolve().parents[1] / "源码"))).resolve()
STUB_MODE = os.environ.get("TEST_STUB_MODE", "fixed")
if STUB_MODE not in ("fixed", "evidence"):
    raise ValueError("TEST_STUB_MODE must be fixed or evidence")
SDK = ENGINE / "vendor" / "contest-harness-sdk-1.0.4"
DATASETS = {
    "A": ("cpu-a-guide-20261110-v1", "classification", "macro_f1", "class"),
    "B": ("cpu-b-rul-20261110-v1", "regression", "rmse", "minutes"),
    "C": ("cpu-c-guide-20261110-v1", "regression", "rmse", "cycles"),
}
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
PUBLIC_PROMPT = "仅使用公开投影，依据历史和公开验证选择本轮模型。"
LIMIT = 64 * 1024 * 1024
PROCESS_TIMEOUT = 150


def json_line(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def worker(operation):
    """Map platform mounts into the temporary host directory on Windows or Linux."""
    from contest_harness.round import ParentView
    import contest_harness.predict as sdk_predict
    import contest_submission

    original = ParentView.__init__

    def local_parent(self, frame):
        original(self, frame)
        self.root = Path(os.environ["LOCAL_HARNESS_PARENT"])

    ParentView.__init__ = local_parent
    sdk_predict.model_dir = lambda: Path(os.environ["LOCAL_HARNESS_MODEL"])
    contest_submission.WORKSPACE_ROOT = Path(os.environ["LOCAL_HARNESS_WORKSPACE"])
    entry = ENGINE / "harness.py" if INSTALLED else SDK / "template" / "harness.py"
    sys.argv = [str(entry), operation]
    runpy.run_path(sys.argv[0], run_name="__main__")


def worker_env(root, *, parent=None, model=None):
    pass_through = (
        "PATH", "SystemRoot", "WINDIR", "TEMP", "TMP", "TMPDIR",
        "XUHENG_SWANLAB_DIR", "XUHENG_INCLUDE_STRATEGY_HINT",
        "TEST_HARNESS_SOURCE", "TEST_STUB_MODE",
    )
    env = {key: os.environ[key] for key in pass_through if key in os.environ}
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, (ENGINE, ENGINE / "src", SDK))),
        VERIFY_INSTALLED_HARNESS="1" if INSTALLED else "0",
        TEST_HARNESS_SOURCE=str(ENGINE),
        TEST_STUB_MODE=STUB_MODE,
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        LOCAL_HARNESS_WORKSPACE=str(root),
        LOCAL_HARNESS_PARENT=str(parent or root),
        LOCAL_HARNESS_MODEL=str(model or root),
    )
    return env


def worker_command(operation):
    return [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", operation]


def write_message(process, message):
    process.stdin.write(json_line(message))
    process.stdin.flush()


def listen(process):
    result = Queue()

    def collect():
        for line in process.stdout:
            result.put(line)
        result.put("")

    Thread(target=collect, daemon=True).start()
    return result


def receive(queue):
    line = queue.get(timeout=PROCESS_TIMEOUT)
    if not line:
        raise RuntimeError("SDK closed its response stream")
    return json.loads(line)


def artifact_receipt(artifact_id, artifact, files):
    manifest = [
        {"path": name, "sha256": digest(data), "size_bytes": len(data)}
        for name, data in sorted(files.items())
    ]
    return {
        "artifact_id": artifact_id,
        "artifact": artifact,
        "artifact_sha256": digest(json_line(manifest).encode("utf-8")),
        "files": manifest,
    }


def local_metrics(key, rows, responses):
    if len(rows) != len(responses):
        raise ValueError("prediction count differs from public validation rows")
    if key == "A":
        truth = Counter(row["answer"] for row in rows)
        predicted = Counter()
        correct = Counter()
        for row, response in zip(rows, responses):
            output = max(response["outputs"], key=lambda item: item["score"])["label"]
            predicted[output] += 1
            if output == row["answer"]:
                correct[output] += 1
        labels = truth.keys() | predicted.keys()
        return {
            "macro_f1": math.fsum(2 * correct[c] / (truth[c] + predicted[c]) for c in labels)
            / len(labels),
            "accuracy": correct.total() / len(rows),
            "acetaldehyde_correct": correct["Acetaldehyde"],
            "acetaldehyde_support": truth["Acetaldehyde"],
        }
    errors = [answer["outputs"]["value"] - row["answer"] for row, answer in zip(rows, responses)]
    result = {
        "rmse": math.sqrt(math.fsum(error * error for error in errors) / len(errors)),
        "mae": math.fsum(abs(error) for error in errors) / len(errors),
    }
    near = [max(error, 0) for row, error in zip(rows, errors) if row["answer"] <= (120 if key == "B" else 30)]
    if near:
        result.update(near_failure_support=len(near), near_failure_p90=float(np.quantile(near, .9)))
    if key == "C":
        result["nasa_score"] = math.fsum(
            math.expm1(error / 10 if error >= 0 else -error / 13) for error in errors
        )
    return result


def predict(key, receipt, directory, rows):
    if receipt["artifact"]["predict_argv"] != PREDICT_ARGV:
        raise RuntimeError("candidate predict command departs from the SDK entry")
    task = DATASETS[key][1]
    env = worker_env(directory, model=directory)
    context = {
        "protocol": "contest.predict-context.v1",
        "dataset_key": key,
        "task": task,
        "artifact": receipt["artifact"],
        "artifact_id": receipt["artifact_id"],
    }
    env.update(
        CONTEST_ARTIFACT_PATH=str(directory / receipt["artifact"]["checkpoint_paths"][0]),
        CONTEST_ARTIFACT_MANIFEST=json_line(receipt),
        CONTEST_PREDICTION_CONTEXT=json_line(context),
        CONTEST_DATASET_KEY=key,
        CONTEST_TASK=task,
    )
    requests = [{"task": task, "inputs": row["inputs"]} for row in rows]
    command = worker_command("predict")
    options = dict(cwd=ENGINE, env=env, text=True, encoding="utf-8")
    if len(rows) <= 2:
        with subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options
        ) as process:
            queue = listen(process)
            try:
                results = []
                for request in requests:
                    write_message(process, request)
                    results.append(receive(queue))
                process.stdin.close()
                if process.wait(timeout=PROCESS_TIMEOUT):
                    raise RuntimeError(process.stderr.read())
            finally:
                if process.poll() is None:
                    process.kill()
            return results
    completed = subprocess.run(
        command,
        input="".join(map(json_line, requests)),
        capture_output=True,
        timeout=PROCESS_TIMEOUT,
        check=False,
        **options,
    )
    if completed.returncode:
        raise RuntimeError(completed.stderr)
    return [json.loads(line) for line in completed.stdout.splitlines()]


def child_cpu_seconds():
    """Waited-for local child user+system CPU; absent on unsupported hosts."""
    try:
        import resource
        measured = resource.getrusage(resource.RUSAGE_CHILDREN)
        return measured.ru_utime + measured.ru_stime
    except (ImportError, AttributeError, OSError):
        return None


def cpu_delta(before):
    after = child_cpu_seconds()
    return None if before is None or after is None else max(0., after - before)


def same_number(actual, declared, field):
    if (isinstance(declared, bool) or not isinstance(declared, (int, float))
            or not math.isfinite(declared)
            or not math.isclose(float(actual), float(declared), rel_tol=1e-10, abs_tol=1e-10)):
        raise RuntimeError("independent risk/metric mismatch: " + field)


def independently_check_risk(key, rows, parent_outputs, candidate_outputs, declared, parent_metrics, candidate_metrics):
    """Use actual current-parent and persisted-candidate SDK predictions.

    Numerical metric agreement uses 1e-10 only as an equivalence check. The
    adoption decision retains production's >1e-9 improvement and one-ULP P90
    rule; this function does not enlarge the production acceptance threshold.
    """
    if not isinstance(declared, dict):
        raise RuntimeError("candidate did not declare its measured production risk")
    if key == "A":
        before = [max(row["outputs"], key=lambda p: p["score"])["label"] for row in parent_outputs]
        after = [max(row["outputs"], key=lambda p: p["score"])["label"] for row in candidate_outputs]
        names = declared.get("classes")
        if not isinstance(names, list) or not names:
            raise RuntimeError("A risk classes missing")
        labels = [row["answer"] for row in rows]
        observed, regressions, supported = [], [], []
        for entry in names:
            name = entry["class"]
            indices = [i for i, label in enumerate(labels) if label == name]
            count = len(indices)
            b = sum(before[i] == name for i in indices) / count if count else None
            a = sum(after[i] == name for i in indices) / count if count else None
            if entry["support"] != count:
                raise RuntimeError("A class support differs from independent predictions")
            if count:
                same_number(b, entry["parent_recall"], "A parent recall")
                same_number(a, entry["candidate_recall"], "A candidate recall")
            elif entry.get("parent_recall") is not None or entry.get("candidate_recall") is not None:
                raise RuntimeError("A empty-class recall must be unavailable")
            if count >= 20:
                supported.append(name)
                if b - a > .15:
                    regressions.append(name)
            observed.append({"class": name, "support": count, "parent_recall": b, "candidate_recall": a})
        if not (set(labels) | set(before) | set(after)) <= {row["class"] for row in names}:
            raise RuntimeError("A risk declaration omitted a measured class")
        evaluated, raw_passes = bool(supported), not regressions
        result = {"evaluated": evaluated, "passes": raw_passes, "guard": "class_recall", "classes": observed}
    else:
        limit = 120. if key == "B" else 30.
        indices = [i for i, row in enumerate(rows) if row["answer"] <= limit]
        count = len(indices)
        evaluated = count >= 20
        raw_passes = True
        result = {"evaluated": evaluated, "guard": "near_failure_overestimate_p90", "support": count, "near_failure_limit": limit}
        if declared.get("support") != count or declared.get("near_failure_limit") != limit:
            raise RuntimeError("near-failure support or threshold mismatch")
        if evaluated:
            parent_p90 = float(np.quantile([max(parent_outputs[i]["outputs"]["value"] - rows[i]["answer"], 0.) for i in indices], .9))
            candidate_p90 = float(np.quantile([max(candidate_outputs[i]["outputs"]["value"] - rows[i]["answer"], 0.) for i in indices], .9))
            same_number(parent_p90, declared.get("parent_p90"), "parent near P90")
            same_number(candidate_p90, declared.get("candidate_p90"), "candidate near P90")
            raw_passes = candidate_p90 <= math.nextafter(parent_p90, math.inf)
            result.update(parent_p90=parent_p90, candidate_p90=candidate_p90)
        result["passes"] = raw_passes
    if declared.get("evaluated") is not evaluated or declared.get("passes") is not raw_passes or declared.get("guard") != result["guard"]:
        raise RuntimeError("production risk decision differs from independent current-parent predictions")
    if key == "C":
        b, a = parent_metrics.get("nasa_score"), candidate_metrics.get("nasa_score")
        measured = all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 for value in (b, a))
        nasa_pass = measured and a <= math.nextafter(b, math.inf)
        result["nasa"] = {"evaluated": measured, "passes": nasa_pass, "parent": b, "candidate": a}
        result["passes"] = raw_passes and nasa_pass
    return result


class LocalHost:
    """Handle only the workspace-v2 frames the team's submission uses."""

    def __init__(self, key, root, start, history, rows):
        self.key, self.root, self.start, self.history, self.rows = key, root, start, history, rows
        self.uploads = {}
        self.events = []
        self.calls = []
        self.candidate = None
        self.candidate_metrics = None
        self.state_path = None
        self.state_sha256 = ""
        self.parent_directory = None
        self.candidate_configuration = None
        self.parent_outputs = None
        self.candidate_outputs = None
        self.stub_advice = None
        self.test_host_diagnostics = {"stub_mode": STUB_MODE, "real_model_calls": 0, "token_usage": None}

    def upload_reply(self, frame):
        kind = frame["type"]
        if kind == "upload_begin_request":
            upload_id = str(len(self.uploads))
            manifest = {item["path"]: item for item in frame["files"]}
            if len(manifest) != len(frame["files"]) or sum(
                item["size_bytes"] for item in manifest.values()
            ) > LIMIT:
                raise RuntimeError("invalid upload manifest")
            for name in manifest:
                path = PurePosixPath(name)
                if path.is_absolute() or ".." in path.parts or "\\" in name or not path.parts:
                    raise RuntimeError(f"unsafe upload path: {name}")
            self.uploads[upload_id] = (manifest, {name: bytearray() for name in manifest})
            return {"type": "upload_begin_response", "upload_id": upload_id}
        upload_id = frame["upload_id"]
        manifest, content = self.uploads[upload_id]
        if kind == "upload_chunk_request":
            data = content[frame["path"]]
            if frame["offset"] != len(data):
                raise RuntimeError("incorrect upload offset")
            data.extend(base64.b64decode(frame["data_base64"], validate=True))
            if len(data) > manifest[frame["path"]]["size_bytes"]:
                raise RuntimeError("upload exceeds advertised size")
            return {"type": "upload_chunk_response", "offset": len(data)}
        for name, data in content.items():
            if len(data) != manifest[name]["size_bytes"] or digest(data) != manifest[name]["sha256"]:
                raise RuntimeError("upload SHA-256 or size mismatch")
        return {"type": "upload_finish_response", "upload_id": upload_id}

    def uploaded_files(self, frame, directory):
        _, content = self.uploads.pop(frame["upload_id"])
        files = {name: bytes(data) for name, data in content.items()}
        directory.mkdir()
        for name, data in files.items():
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return files

    def answer(self, frame):
        kind = frame["type"]
        if kind.startswith("upload_"):
            return self.upload_reply(frame)
        if kind == "history_request":
            return {"type": "history_response", "records": self.history}
        if kind == "candidate_request":
            if frame["parent_checkpoint_sha256"] != self.start["parent_checkpoint_sha256"]:
                raise RuntimeError("candidate changed the supplied parent SHA-256")
            if frame["parent_artifact_id"] != self.start["parent_artifact"]["artifact_id"]:
                raise RuntimeError("candidate changed the supplied parent ID")
            candidate_dir = self.root / "measured-candidate"
            files = self.uploaded_files(frame, candidate_dir)
            if frame["artifact"]["checkpoint_paths"] != ["checkpoint.npz"]:
                raise RuntimeError("candidate must declare checkpoint.npz")
            artifact_id = f"offline-{self.key}-candidate-{self.start['round_index']}"
            self.candidate = artifact_receipt(artifact_id, frame["artifact"], files)
            started, cpu_before = perf_counter(), child_cpu_seconds()
            self.candidate_outputs = predict(self.key, self.candidate, candidate_dir, self.rows)
            self.candidate_metrics = local_metrics(self.key, self.rows, self.candidate_outputs)
            self.test_host_diagnostics.update(candidate_independent_prediction_wall_seconds=perf_counter()-started,
                candidate_independent_prediction_child_cpu_seconds=cpu_delta(cpu_before))
            self.candidate_configuration = json.loads(json.dumps(frame["configuration"]))
            if self.parent_directory is None:
                raise RuntimeError("test host did not bind the actual parent directory")
            started, cpu_before = perf_counter(), child_cpu_seconds()
            self.parent_outputs = predict(self.key, self.start["parent_artifact"], self.parent_directory, self.rows)
            independently_measured_parent = local_metrics(self.key, self.rows, self.parent_outputs)
            metric = DATASETS[self.key][2]
            same_number(independently_measured_parent[metric], self.start["current_validation"]["metrics"][metric], "current parent primary")
            self.test_host_diagnostics.update(extra_parent_verification_wall_seconds=perf_counter()-started,
                extra_parent_verification_child_cpu_seconds=cpu_delta(cpu_before))
            started = perf_counter()
            self.test_host_diagnostics["risk_check"] = independently_check_risk(
                self.key, self.rows, self.parent_outputs, self.candidate_outputs,
                self.candidate_configuration.get("validation_risk"), independently_measured_parent, self.candidate_metrics)
            self.test_host_diagnostics["risk_check_wall_seconds"] = perf_counter()-started
            return {
                "type": "candidate_response",
                "artifact_id": artifact_id,
                "summary": {"metrics": self.candidate_metrics},
            }
        if kind == "model_request":
            if self.candidate_metrics is None or "history_request" not in self.events:
                raise RuntimeError("selection must use history and a measured candidate")
            if any(PUBLIC_PROMPT in message.get("content", "") for message in frame["messages"]):
                raise RuntimeError("official prompt was duplicated in the request")
            if frame["max_tokens"] > self.start["max_output_tokens"]:
                raise RuntimeError("model request exceeds the output cap")
            if frame.get("enable_thinking") is not False or frame.get("response_format") != {"type": "json_object"}:
                raise RuntimeError("the selection request should use short structured output")
            iteration = self.start["round_index"]
            metric = DATASETS[self.key][2]
            parent_value = self.start["current_validation"]["metrics"][metric]
            candidate_value = self.candidate_metrics[metric]
            improvement = candidate_value-parent_value if self.key == "A" else parent_value-candidate_value
            measured_risk = self.test_host_diagnostics["risk_check"]
            improved = improvement > 1e-9
            allowed = improved and measured_risk["evaluated"] and measured_risk["passes"]
            user_messages = [message for message in frame["messages"] if message.get("role") == "user"]
            if len(user_messages) != 1:
                raise RuntimeError("expected one current-evidence message")
            request_evidence = json.loads(user_messages[0]["content"])
            same_number(parent_value, request_evidence.get("parent_value"), "request parent primary")
            same_number(candidate_value, request_evidence.get("candidate_value"), "request candidate primary")
            if (request_evidence.get("current_metric_improved") is not improved
                    or request_evidence.get("risk_evaluated") is not measured_risk["evaluated"]
                    or request_evidence.get("risk_passes") is not bool(measured_risk["evaluated"] and measured_risk["passes"])):
                raise RuntimeError("model request does not describe the actual measured primary/risk gates")
            selection = ("candidate" if allowed else "parent") if STUB_MODE == "evidence" else ("parent" if iteration == 2 else "candidate")
            self.stub_advice = selection
            content = json_line({"selection": selection}).strip()
            self.test_host_diagnostics.update(request_frame_utf8_bytes=len(json_line(frame).encode("utf-8")),
                request_message_text_utf8_bytes=sum(len(str(message.get("content", "")).encode("utf-8")) for message in frame["messages"]),
                response_text_utf8_bytes=len(content.encode("utf-8")), max_tokens=frame["max_tokens"],
                advice=selection, measured_primary_improved=improved, measured_non_llm_gate_passes=bool(allowed))
            call_id = f"offline-stub-{self.key}-round-{iteration}"
            self.calls.append(call_id)
            reply = {
                "type": "model_response",
                "call_id": call_id,
                "response": {"choices": [{"message": {"role": "assistant", "content": content},
                                          "finish_reason": "stop"}]},
            }
            self.test_host_diagnostics["response_frame_utf8_bytes"] = len(json_line({**reply, "id": frame["id"]}).encode("utf-8"))
            return reply
        if kind == "state_request":
            if frame["parent_state_sha256"] != self.start["state_sha256"]:
                raise RuntimeError("state does not descend from the supplied state")
            self.state_path = self.root / "saved-state"
            files = self.uploaded_files(frame, self.state_path)
            self.state_sha256 = digest(json_line({
                name: digest(data) for name, data in sorted(files.items())
            }).encode("utf-8"))
            return {"type": "state_response", "state_sha256": self.state_sha256}
        raise RuntimeError(f"unexpected message: {kind}")

    def run(self, parent, log_path):
        self.parent_directory = parent
        run_started, cpu_before = perf_counter(), child_cpu_seconds()
        workspace = self.root / "workspace"
        workspace.mkdir()
        env = worker_env(workspace, parent=parent)
        with log_path.open("w", encoding="utf-8") as stderr, subprocess.Popen(
            worker_command("train"), cwd=ENGINE, env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=stderr, text=True, encoding="utf-8",
        ) as process:
            queue = listen(process)
            try:
                write_message(process, self.start)
                sequence = 0
                while True:
                    frame = receive(queue)
                    kind = frame["type"]
                    self.events.append(kind)
                    if kind == "round_failed":
                        raise RuntimeError(f"{frame['error']} (see {log_path})")
                    if kind == "round_complete":
                        record = frame["record"]
                        if record["model_call_ids"] != self.calls or len(self.calls) != 1:
                            raise RuntimeError("finish did not cite its sole real local stub receipt")
                        if record["history_ids"] != [item["id"] for item in self.history]:
                            raise RuntimeError("finish did not cite the history it requested")
                        write_message(process, {"type": "round_ack", "accepted": True})
                        process.stdin.close()
                        if process.wait(timeout=PROCESS_TIMEOUT):
                            raise RuntimeError(f"SDK failed after finish: {log_path}")
                        self.test_host_diagnostics.update(local_protocol_round_wall_seconds=perf_counter()-run_started,
                            local_protocol_round_child_cpu_seconds=cpu_delta(cpu_before),
                            child_cpu_scope="waited training worker plus independent candidate/parent prediction workers; excludes host Python CPU and subsequent selected two-row stream check")
                        return record
                    if frame["id"] != sequence:
                        raise RuntimeError("SDK request sequence changed")
                    write_message(process, {**self.answer(frame), "id": sequence})
                    sequence += 1
            finally:
                if process.poll() is None:
                    process.kill()


def assert_continuation(parent, candidate):
    with np.load(parent, allow_pickle=False) as source, np.load(candidate, allow_pickle=False) as result:
        source_meta, result_meta = (json.loads(str(archive["metadata"])) for archive in (source, result))
        if result_meta["steps"] <= source_meta["steps"] or result_meta["epochs"] <= source_meta["epochs"]:
            raise RuntimeError("parent optimizer steps and training epochs did not continue")
        for field in ("seed", "paths", "classes", "target_mean", "target_scale"):
            if source_meta.get(field) != result_meta.get(field):
                raise RuntimeError(f"parent metadata changed: {field}")
        for field in ("scale", "mean"):
            if not np.array_equal(source[field], result[field]):
                raise RuntimeError(f"parent scaler changed: {field}")
        for group in ("w", "adam_first_"):
            if not any(
                name.startswith(group) and not np.array_equal(source[name], result[name])
                for name in source.files
            ):
                raise RuntimeError(f"candidate did not update checkpoint group {group}")
        return source_meta["steps"], result_meta["steps"]


def run_dataset(key, root, output, data_root, rounds):
    bundle_name, task, metric, unit = DATASETS[key]
    bundle = data_root / f"contest_{key.lower()}" / bundle_name
    train = bundle / "public" / "train.jsonl"
    validation = bundle / "public" / "validation.jsonl"
    rows = read_rows(validation)
    original = bundle / "checkpoint.npz"
    original_sha = digest(original.read_bytes())
    if original_sha != json.loads((bundle / "baseline-info.json").read_text(encoding="utf-8"))[
        "checkpoint_sha256"
    ]:
        raise RuntimeError(f"official starting checkpoint differs from {bundle_name} manifest")
    parent_dir = root / "official-baseline"
    parent_dir.mkdir()
    shutil.copyfile(original, parent_dir / "checkpoint.npz")
    artifact = {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [], "predict_argv": PREDICT_ARGV}
    parent = artifact_receipt(f"official-public-baseline-{key}", artifact, {
        "checkpoint.npz": (parent_dir / "checkpoint.npz").read_bytes()
    })
    metrics = local_metrics(key, rows, predict(key, parent, parent_dir, rows))
    baseline_metrics = metrics
    history = []
    evidence = []
    state_path = None
    state_sha256 = ""
    for iteration in range(1, rounds + 1):
        directory = root / f"round-{iteration}"
        directory.mkdir()
        parent_sha = digest((parent_dir / "checkpoint.npz").read_bytes())
        frame = {
            "type": "start",
            "protocol": "contest.harness.workspace.v2",
            "run_id": "official-public-baselines-local-host",
            "dataset_key": key,
            "round_index": iteration,
            "stage_id": f"public-development-{iteration}",
            "prompt": PUBLIC_PROMPT,
            "prompt_version": "industrial-workspace-flexible-v3",
            "rounds_per_dataset": 10,
            "parent_checkpoint_sha256": parent_sha,
            "parent_artifact": parent,
            "artifacts": [parent],
            "task_contract": {
                "dataset_key": key, "task": task, "metric": metric, "target_unit": unit,
                "metric_direction": "higher" if key == "A" else "lower",
                "public_projection": {
                    "train_path": str(train), "validation_path": str(validation),
                    "row_fields": ["id", "inputs", "answer"],
                },
            },
            "model_name": "offline:no-provider",
            "max_output_tokens": 128,
            "resource_limits": {
                "artifact_upload_protocol": "chunked-v1",
                "artifact_bytes": LIMIT, "state_bytes": LIMIT,
                "candidate_upload_bytes_per_round": LIMIT,
                "state_upload_bytes_per_round": LIMIT,
            },
            "current_validation": {"metrics": metrics},
            "state_path": str(state_path) if state_path else None,
            "state_sha256": state_sha256,
            "wall_seconds": PROCESS_TIMEOUT,
        }
        host = LocalHost(key, directory, frame, history, rows)
        record = host.run(parent_dir, output / f"{key}-round-{iteration}-stderr.log")
        candidate_dir = directory / "measured-candidate"
        candidate_file = candidate_dir / "checkpoint.npz"
        initial_steps, final_steps = assert_continuation(parent_dir / "checkpoint.npz", candidate_file)
        training = json.loads((candidate_dir / "training.json").read_text(encoding="utf-8"))
        if not math.isclose(training["validation_after"][metric], host.candidate_metrics[metric], rel_tol=1e-10):
            raise RuntimeError("independent SDK prediction disagrees with the training report")
        configuration = record["configuration"]
        prior_recipes = {row["finish_record"]["configuration"]["recipe"] for row in evidence
                         if row["finish_record"]["configuration"]["experiment_context"] == configuration["experiment_context"]}
        expected_first = {"A": ("common_gain_js030", 6, .0005), "B": ("phase_balanced", 2, .003),
                          "C": ("bounded_residual", 1, .001)}
        expected_recipe = expected_first[key] if iteration == 1 else None
        if expected_recipe and (configuration["objective"], configuration["epochs"],
                                configuration["learning_rate"]) != expected_recipe:
            raise RuntimeError("unexpected continuation recipe")
        if key == "A" and iteration == 1 and parent_sha.endswith(
            "fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757"
        ):
            if final_steps - initial_steps != 42 or not math.isclose(
                host.candidate_metrics[metric], 0.7279380753418364, abs_tol=1e-9
            ):
                raise RuntimeError("scheme 03 does not reproduce its frozen public training result")
        if key == "B" and iteration > 1 and (
            configuration["epochs"] != 1 or configuration["learning_rate"] > .003
            or configuration["objective"] != "baseline"
            or configuration["recipe_policy"] != "lifetime_phase_then_untried_single_epoch"
        ):
            raise RuntimeError("B did not use a bounded one-epoch continuation")
        if iteration > 1 and key != "B" and configuration["objective"] != "baseline":
            raise RuntimeError("repeated the specialized recipe on the same public projection")
        if configuration["recipe"] in prior_recipes:
            raise RuntimeError("the same continuation experiment was repeated")
        if key == "C":
            nasa = configuration["validation_risk"]["nasa"]
            if configuration["epochs"] != 1 or configuration["objective"] not in ("baseline", "bounded_residual"):
                raise RuntimeError("C did not use matched one-epoch MSE continuation")
            nasa_ok = host.candidate_metrics["nasa_score"] <= math.nextafter(metrics["nasa_score"], math.inf)
            if not nasa["evaluated"] or nasa["passes"] != nasa_ok:
                raise RuntimeError("C did not enforce the paired NASA non-regression gate")
        if configuration["model_reply_valid"] is not True or configuration["model_finish_reason"] != "stop":
            raise RuntimeError("the short model response was not recorded correctly")
        difference = host.candidate_metrics[metric] - metrics[metric]
        improved = (difference if key == "A" else -difference) > 1e-9
        risk = configuration["validation_risk"]
        measured_risk = host.test_host_diagnostics["risk_check"]
        if risk.get("evaluated") is not measured_risk["evaluated"] or risk.get("passes") is not measured_risk["passes"]:
            raise RuntimeError("finish risk disagrees with the independently measured production gates")
        promotion = host.stub_advice == "candidate" and improved and risk["evaluated"] and risk["passes"]
        expected = host.candidate if promotion else parent
        if record["selected_artifact_id"] != expected["artifact_id"]:
            raise RuntimeError("the selected artifact disagrees with the measured promotion gate")
        if host.state_path is None or not (host.state_path / "policy.json").is_file():
            raise RuntimeError("the team submission did not preserve policy state")
        state_path, state_sha256 = host.state_path, host.state_sha256
        persisted_policy = json.loads((state_path / "policy.json").read_text(encoding="utf-8"))
        if persisted_policy["attempts"][-1] != {
            "context": configuration["experiment_context"], "recipe": configuration["recipe"],
            "projection_context": configuration["projection_context"],
        }:
            raise RuntimeError("the round did not save its verified experiment in the next state")
        history = [*history, {
            "id": f"offline-{key}-history-{iteration}", "round_index": iteration,
            **record, "summary": {"metrics": host.candidate_metrics},
        }]
        original_parent_metrics = metrics
        if promotion:
            parent_dir, parent, metrics = candidate_dir, host.candidate, host.candidate_metrics
        selected_sha = digest((parent_dir / "checkpoint.npz").read_bytes())
        outcomes = predict(key, parent, parent_dir, rows[:2])
        if len(outcomes) != 2:
            raise RuntimeError("selected artifact did not answer two requests before EOF")
        evidence.append({
            "round_index": iteration,
            "parent_checkpoint_sha256": parent_sha,
            "candidate_checkpoint_sha256": digest(candidate_file.read_bytes()),
            "selected_checkpoint_sha256": selected_sha,
            "state_sha256": state_sha256,
            "persisted_policy": persisted_policy,
            "candidate_files": host.candidate["files"],
            "initial_optimizer_steps": initial_steps,
            "candidate_optimizer_steps": final_steps,
            "parent_metrics": original_parent_metrics,
            "candidate_metrics": host.candidate_metrics,
            "selected_metrics": metrics,
            "selection": "promote_candidate" if promotion else "keep_parent",
            "streamed_predict_outputs": outcomes,
            "host_events": host.events,
            "test_host_diagnostics": host.test_host_diagnostics,
            "finish_record": record,
        })
        print(f"{key} {iteration}: {evidence[-1]['selection']} {metric}={metrics[metric]:.8f}", flush=True)
    for previous, following in zip(evidence, evidence[1:]):
        if following["parent_checkpoint_sha256"] != previous["selected_checkpoint_sha256"]:
            raise RuntimeError(f"{key}: round {following['round_index']} did not use the previous selected artifact")
    if digest(original.read_bytes()) != original_sha:
        raise RuntimeError(f"{key}: official baseline changed during testing")
    return {
        "public_training_samples": training["train_rows"],
        "public_validation_samples": len(rows),
        "train_sha256": training["train_sha256"],
        "validation_sha256": training["validation_sha256"],
        "units": unit,
        "official_start": baseline_metrics,
        "rounds": evidence,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ENGINE / "data")
    parser.add_argument("--rounds", type=int, choices=range(2, 11), default=2)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="contest-sdk-verify-") as temporary:
        root = Path(temporary)
        described = subprocess.run(
            worker_command("describe"), env=worker_env(root), cwd=ENGINE, capture_output=True,
            text=True, encoding="utf-8", timeout=PROCESS_TIMEOUT, check=True,
        )
        description = json.loads(described.stdout)
        if (
            description["sdk_version"] != "1.0.4"
            or description["protocol"] != "contest.harness.workspace.v2"
            or description["model_access"] != "host_gateway_rpc"
            or set(description["tasks"]) != {"classification", "regression"}
        ):
            raise RuntimeError("wrong submission description")
        results = {}
        for key in DATASETS:
            dataset_root = root / key
            dataset_root.mkdir()
            results[key] = run_dataset(key, dataset_root, output, args.data_root.resolve(), args.rounds)
    selections = {round_result["selection"] for result in results.values() for round_result in result["rounds"]}
    if selections != {"promote_candidate", "keep_parent"}:
        raise RuntimeError("the run must demonstrate both selection branches")
    report = {
        "kind": "offline_public_sdk_host_verification",
        "test_stub_mode": STUB_MODE,
        "test_host_additional_risk_verification": True,
        "token_usage": None,
        "python": sys.version,
        "numpy": np.__version__,
        "description": description,
        "scope": "Actual CPU training and public predictions, local protocol host and model stub. No official scores.",
        "real_model_calls": 0,
        "platform_trial_attempts": 0,
        "using_installed_image_entry": INSTALLED,
        "rounds_per_dataset": args.rounds,
        "datasets": results,
    }
    (output / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        main()
