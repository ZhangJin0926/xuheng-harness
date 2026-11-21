"""Continue the platform's industrial model and select a measured candidate."""

import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import mkdtemp

from contest_harness import HarnessError
from evo_engine.contest_model import predict_inputs, train_candidate

TASKS = ("classification", "regression")
WORKSPACE_ROOT = Path("/workspace")
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
ARTIFACT_LIMIT = 64 * 1024 * 1024
PROFILES = {"balanced": 1.0, "conservative": 0.5}
# The metric and unit are specific to the released model family.
CONTRACTS = {
    "A": ("classification", "macro_f1", "higher", 0.001),
    "B": ("regression", "rmse", "lower", 0.003),
    "C": ("regression", "rmse", "lower", 0.001),
}


def _checkpoint(rnd):
    declared = rnd.parent.descriptor["checkpoint_paths"]
    matches = [name for name in declared if Path(name).name == "checkpoint.npz"]
    if len(matches) != 1:
        raise HarnessError("PARENT_CHECKPOINT_REQUIRED")
    path = rnd.parent.path(matches[0])
    if path.stat().st_size > ARTIFACT_LIMIT:
        raise HarnessError("PARENT_CHECKPOINT_TOO_LARGE")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != rnd.parent.checkpoint_sha256.removeprefix("sha256:"):
        raise HarnessError("PARENT_DIGEST_MISMATCH", matches[0])
    return path, "sha256:" + actual


def _number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            if math.isfinite(value):
                return value
        except OverflowError:
            pass
    return None


def _metric(summary, name):
    if not isinstance(summary, dict):
        return None
    metrics = summary.get("metrics", summary)
    if isinstance(metrics, dict):
        value = metrics.get(name)
        return _number(value)
    return None


def _response(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        _, _, body = text.partition("\n")
        text = body[:-3].strip()
    try:
        result = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return {}
    if not isinstance(result, dict):
        return {}
    selection = result.get("selection")
    profile = result.get("next_profile")
    reason = result.get("reason")
    if (
        selection not in ("candidate", "parent")
        or profile not in ("balanced", "conservative")
        or not isinstance(reason, str)
        or not reason.strip()
    ):
        return {}
    return {"selection": selection, "next_profile": profile, "reason": reason.strip()[:300]}


def _read_profile(state, dataset_key, round_index):
    file = state / "policy.json"
    if not file.is_file() or file.stat().st_size > 4096:
        return "balanced"
    try:
        prior = json.loads(file.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        return "balanced"
    if (
        isinstance(prior, dict)
        and prior.get("dataset_key") == dataset_key
        and prior.get("round_index") == round_index - 1
        and prior.get("next_profile") in ("balanced", "conservative")
    ):
        return prior["next_profile"]
    return "balanced"


def _history_context(history):
    """Include recent measured decisions without embedding whole records."""
    fields = ("metric", "parent_value", "candidate_value", "selection", "learning_rate", "profile")
    records = []
    for entry in history[-3:]:
        config = entry.get("configuration")
        abridged = {key: config.get(key) for key in fields} if isinstance(config, dict) else {}
        records.append({"id": entry["id"], "round": entry.get("round_index"), "experiment": abridged})
    return records


def _decision_message(summary):
    return [
        {
            "role": "system",
            "content": (
                "You are the experiment reviewer for a CPU industrial model. "
                "Use current platform validation measurements and prior experiments. "
                "Choose the new candidate only when it strictly improves the primary metric. "
                "If either measure is absent, keep the parent. "
                "Suggest balanced (current base learning rate) or conservative (one half) "
                "for the next round. Return only a JSON object with string fields selection "
                "(candidate or parent), reason, and next_profile (balanced or conservative)."
            ),
        },
        {"role": "user", "content": json.dumps(summary, ensure_ascii=False, allow_nan=False)},
    ]


def _select(advice, parent, candidate, direction):
    if parent is None or candidate is None:
        return "parent", "Kept the parent because the platform did not supply both comparable metrics."
    if not advice:
        return "parent", "Kept the parent because the model reply did not match the decision schema."
    improvement = candidate - parent if direction == "higher" else parent - candidate
    reason = advice["reason"]
    if advice["selection"] == "parent":
        return "parent", f"Kept the parent as recommended by the model. {reason}"
    if improvement <= 1e-9:
        return "parent", f"Rejected the suggested candidate because the primary metric did not improve. {reason}"
    return "candidate", f"Accepted the model's suggested candidate after checking the measured improvement. {reason}"


def train(rnd):
    task, metric, direction, base_lr = CONTRACTS[rnd.dataset_key]
    if rnd.task.get("task") != task:
        raise HarnessError("TASK_CONTRACT_MISMATCH", rnd.dataset_key)
    # The published scoring direction is checked when the start frame includes it.
    if rnd.task.get("metric", metric) != metric or rnd.task.get("metric_direction", direction) != direction:
        raise HarnessError("METRIC_CONTRACT_MISMATCH", rnd.dataset_key)

    parent, parent_digest = _checkpoint(rnd)
    history = rnd.history()
    work = Path(mkdtemp(prefix=f"xuheng-{rnd.dataset_key}-{rnd.round_index}-", dir=WORKSPACE_ROOT))
    state = rnd.state_workspace(work / "state")
    profile = _read_profile(state, rnd.dataset_key, rnd.round_index)
    learning_rate = base_lr * PROFILES[profile]
    candidate_dir = work / "candidate"
    report = train_candidate(
        rnd.dataset_key, Path(rnd.data.train_path), Path(rnd.data.validation_path),
        parent, candidate_dir, epochs=1, learning_rate=learning_rate,
        stage_id=rnd.stage_id or f"round-{rnd.round_index}",
    )
    if report["parent_checkpoint_sha256"] != parent_digest or report["final_steps"] <= report["initial_steps"]:
        raise HarnessError("CONTINUATION_NOT_VERIFIED")
    artifact_bytes = sum(path.stat().st_size for path in candidate_dir.iterdir() if path.is_file())
    if artifact_bytes > ARTIFACT_LIMIT:
        raise HarnessError("ARTIFACT_TOO_LARGE")

    hypothesis = f"A one-epoch update could improve {metric} with {profile} learning rate."
    change = f"Continued Adam from the supplied parent for one epoch at learning rate {learning_rate}."
    configuration = {
        "dataset": rnd.dataset_key, "round": rnd.round_index, "metric": metric,
        "profile": profile, "learning_rate": learning_rate, "epochs": 1,
        "parent_checkpoint_sha256": parent_digest, "candidate_checkpoint_sha256": report["checkpoint_sha256"],
        "initial_steps": report["initial_steps"], "final_steps": report["final_steps"],
        "training_seconds": report["training_seconds"], "artifact_bytes": artifact_bytes,
    }
    submission = rnd.submit_candidate(
        candidate_dir, hypothesis=hypothesis, change_summary=change, configuration=configuration,
        seed=report["seed"], checkpoint_paths=["checkpoint.npz"], predict_argv=PREDICT_ARGV,
    )
    parent_value = _metric(rnd.frame.get("current_validation"), metric)
    candidate_value = _metric(submission.get("summary"), metric)
    evidence = {
        "dataset": rnd.dataset_key, "round": rnd.round_index, "metric": metric, "direction": direction,
        "parent_value": parent_value, "candidate_value": candidate_value, "experiment": configuration,
        "history": _history_context(history),
    }
    receipt = rnd.model(_decision_message(evidence), max_tokens=min(512, rnd.max_output_tokens), temperature=0)
    advice = _response(receipt.text)
    selection, reason = _select(advice, parent_value, candidate_value, direction)
    next_profile = advice.get("next_profile", "conservative")
    policy = {"dataset_key": rnd.dataset_key, "round_index": rnd.round_index, "next_profile": next_profile}
    (state / "policy.json").write_text(json.dumps(policy) + "\n", encoding="utf-8")
    rnd.save_state(state)

    usage = receipt.response.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    final_configuration = {
        **configuration, "parent_value": parent_value, "candidate_value": candidate_value,
        "selection": selection, "next_profile": next_profile, "model_recommendation": advice.get("selection"),
        "model_usage": {key: _number(usage.get(key)) for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
    }
    selected = submission["artifact_id"] if selection == "candidate" else rnd.parent.artifact_id
    rnd.finish(
        selected_artifact_id=selected, hypothesis=hypothesis, change_summary=change,
        reason=reason, configuration=final_configuration, seed=report["seed"],
        history_ids=[item["id"] for item in history], model_call_ids=[receipt.call_id],
    )


def predict(sample, model_dir):
    dataset = sample.dataset_key or os.environ.get("CONTEST_DATASET_KEY")
    if not dataset and sample.task == "classification":
        dataset = "A"
    if dataset not in CONTRACTS or CONTRACTS[dataset][0] != sample.task:
        raise HarnessError("PREDICTION_DATASET_REQUIRED", sample.task)
    root = Path(model_dir).resolve()
    selected = Path(os.environ.get("CONTEST_ARTIFACT_PATH", root / "checkpoint.npz"))
    if not selected.is_absolute():
        selected = root / selected
    if selected.is_symlink() or not selected.resolve().is_relative_to(root) or not selected.is_file():
        raise HarnessError("PREDICTION_CHECKPOINT_INVALID")
    return predict_inputs(dataset, selected, sample.inputs)
