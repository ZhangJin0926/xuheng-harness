"""Continue the platform's industrial model and select a measured candidate."""

import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import mkdtemp

from contest_harness import HarnessError
from evo_engine.contest_model import _summarize_risk, predict_inputs, train_candidate_with_risk
from evo_engine.review_protocol import compact_message, current_metric_improved
from evo_engine.strategy_catalog import review_hint
from evo_engine.swan_records import record_round

TASKS = ("classification", "regression")
WORKSPACE_ROOT = Path("/workspace")
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
ARTIFACT_LIMIT = 64 * 1024 * 1024
RECIPES = (
    (1, 1.0), (1, 0.5), (2, 0.5), (1, 0.25), (2, 0.25),
    (2, 1.0), (1, 0.125), (3, 0.5), (2, 0.125), (3, 0.25),
    (6, 0.5), (2, 1.0), (1, 1.0), (6, 0.5),
    (1, 0.0625), (1, 0.03125), (1, 0.015625), (1, 0.0078125), (1, 0.00390625), (1, 0.75),
    (1, 1.0),
)
STANDARD_RECIPES = range(10)
CONTINUATION_RECIPES = {
    "B": (15, 16, 17, 18, 14, 6, 3, 1, 0),
    "C": (0, 1, 19, 3, 6, 14, 15, 16, 17, 18),
}
PREFERRED_RECIPES = {"A": 13, "B": 11, "C": 20}
OBJECTIVES = {
    10: "sensor_gain", 11: "phase_balanced", 12: "near_aware", 13: "common_gain_js030",
    20: "bounded_residual",
}
OBJECTIVE_CHANGES = {
    "sensor_gain": " Mixed original training rows with a common gain on absolute sensor responses.",
    "common_gain_js030": " Paired raw and gain-shifted sensor rows with a 0.3 Jensen-Shannon consistency penalty.",
    "phase_balanced": " Reweighted the three lifetime ranges in the training data.",
    "near_aware": " Upweighted training rows at or below 30 cycles, especially overestimates.",
    "bounded_residual": (
        " Fit a CPU residual tree ensemble using training rows only, with per-condition centering "
        "and corrections bounded to [-60, 12] cycles."
    ),
}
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


def _check_nasa(risk, parent_summary, candidate_summary):
    """Require a comparable C penalty and never trade a worse tail for lower RMSE."""
    parent = _metric(parent_summary, "nasa_score")
    candidate = _metric(candidate_summary, "nasa_score")
    measured = parent is not None and candidate is not None and min(parent, candidate) >= 0
    nasa = {"evaluated": measured, "passes": False}
    if measured:
        # Allow only roundoff between equivalent predictions.
        passes = candidate <= math.nextafter(float(parent), math.inf)
        nasa.update(parent=parent, candidate=candidate, passes=passes)
    if not nasa["passes"]:
        risk.update(passes=False, guard="nasa_penalty" if measured else "nasa_score_unavailable")
    risk["nasa"] = nasa


def _response(text):
    text = text.strip()
    if text.startswith("<think>"):
        _, separator, text = text.partition("</think>")
        if not separator:
            return {}
        text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        _, _, body = text.partition("\n")
        text = body[:-3].strip()
    if text in ("candidate", "parent"):
        return {"selection": text}
    try:
        result = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return {}
    if not isinstance(result, dict):
        return {}
    selection = result.get("selection")
    reason = result.get("reason")
    if selection not in ("candidate", "parent"):
        return {}
    return {"selection": selection, "reason": reason.strip()[:160] if isinstance(reason, str) else ""}


def _read_attempts(state, dataset_key, round_index):
    file = state / "policy.json"
    if not file.is_file() or file.stat().st_size > 4096:
        return []
    try:
        prior = json.loads(file.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        return []
    if (
        isinstance(prior, dict)
        and prior.get("dataset_key") == dataset_key
        and prior.get("round_index") == round_index - 1
    ):
        attempts = prior.get("attempts")
        if isinstance(attempts, list):
            return [attempt for attempt in attempts[-10:] if (
                isinstance(attempt, dict) and isinstance(attempt.get("context"), str)
                and len(attempt["context"]) == 64 and type(attempt.get("recipe")) is int
                and 0 <= attempt["recipe"] < len(RECIPES)
            )]
    return []


def _experiment_context(parent_digest, train_path, validation_path):
    fingerprints = [parent_digest]
    for path in (train_path, validation_path):
        with path.open("rb") as stream:
            fingerprints.append(hashlib.file_digest(stream, "sha256").hexdigest())
    experiment = hashlib.sha256(" ".join(fingerprints).encode("ascii")).hexdigest()
    projection = hashlib.sha256(" ".join(fingerprints[1:]).encode("ascii")).hexdigest()
    return experiment, projection


def _confirm_projection(report, projection, validation_path):
    fingerprints = [report[name].removeprefix("sha256:") for name in ("train_sha256", "validation_sha256")]
    actual_projection = hashlib.sha256(" ".join(fingerprints).encode("ascii")).hexdigest()
    try:
        with validation_path.open("rb") as stream:
            current_validation = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise HarnessError("VALIDATION_PROJECTION_CHANGED") from exc
    if actual_projection != projection or current_validation != fingerprints[-1]:
        raise HarnessError("VALIDATION_PROJECTION_CHANGED")


def _preferred_tried(history, attempts, recipe, projection):
    return any(item.get("recipe") == recipe and item.get("projection_context") == projection
               for item in attempts) or any(
        isinstance(config := entry.get("configuration"), dict)
        and config.get("recipe") == recipe and config.get("projection_context") == projection
        for entry in history
    )


def _tested_recipes(history, attempts, context):
    tested = {item["recipe"] for item in attempts if item["context"] == context}
    for entry in history:
        config = entry.get("configuration")
        if isinstance(config, dict) and config.get("experiment_context") == context:
            recipe = config.get("recipe")
            if type(recipe) is int and 0 <= recipe < len(RECIPES):
                tested.add(recipe)
    return tested


def _pick_recipe(dataset, history, attempts, context, projection):
    preferred = PREFERRED_RECIPES[dataset]
    if not _preferred_tried(history, attempts, preferred, projection):
        return preferred
    pool = CONTINUATION_RECIPES.get(dataset, STANDARD_RECIPES)
    tested = _tested_recipes(history, attempts, context)
    return next((index for index in pool if index not in tested), pool[-1])


def _b_forest_contexts(state, round_index, history):
    """Remember the one permitted forest attempt for each actual parent+projection."""
    contexts = []
    file = state / "policy.json"
    if file.is_file() and file.stat().st_size <= 4096:
        try:
            prior = json.loads(file.read_text(encoding="utf-8"))
        except (UnicodeError, json.JSONDecodeError, RecursionError):
            prior = {}
        if isinstance(prior, dict) and prior.get("dataset_key") == "B" and prior.get("round_index") == round_index - 1:
            saved = prior.get("b_forest_contexts")
            if isinstance(saved, list):
                contexts.extend(item for item in saved if isinstance(item, str) and len(item) == 64
                                and all(char in "0123456789abcdef" for char in item))
    for entry in history:
        config = entry.get("configuration")
        if isinstance(config, dict) and config.get("b_forest_attempted") is True:
            item = config.get("experiment_context")
            if isinstance(item, str) and len(item) == 64 and all(char in "0123456789abcdef" for char in item):
                contexts.append(item)
    return list(dict.fromkeys(contexts))[-10:]


def _b_forest_action(parent, history, attempts, contexts, context, projection):
    from contest_baselines.B.model import Model
    from contest_baselines.B.bounded_forest import KEY
    inherited = KEY in Model.load(parent).meta
    if inherited:
        return False, "inherited_single_forest_no_refit"
    if not _preferred_tried(history, attempts, PREFERRED_RECIPES["B"], projection):
        return False, "original_B03_first"
    if context in contexts:
        return False, "same_parent_projection_already_attempted"
    return True, "first_bounded_forest_attempt_for_parent_projection"


def _history_context(history):
    """Include recent measured decisions without embedding whole records."""
    fields = ("parent_value", "candidate_value", "selection", "recipe")
    records = []
    for entry in history[-3:]:
        config = entry.get("configuration")
        abridged = {key: config.get(key) for key in fields} if isinstance(config, dict) else {}
        records.append({"round": entry.get("round_index"), **abridged})
    return records


def _select(advice, parent, candidate, direction, risk, score_guard=None):
    if parent is None or candidate is None:
        return "parent", "Kept the parent because the platform did not supply both comparable metrics."
    if not advice:
        return "parent", "Kept the parent because the model reply did not match the decision schema."
    if not current_metric_improved(parent, candidate, direction):
        return "parent", "Kept the parent because the same-stage primary metric did not improve."
    if score_guard is not None:
        if not score_guard["passes"]:
            return "parent", "Kept the parent because B score-priority checks did not improve."
    else:
        if not risk["evaluated"]:
            return "parent", "Kept the parent because the validation slice had insufficient risk evidence."
        if not risk["passes"]:
            return "parent", f"Kept the parent because the validation risk guard failed: {risk['guard']}."
    suffix = f" {advice['reason']}" if advice.get("reason") else ""
    if advice["selection"] == "parent":
        return "parent", "Kept the parent as recommended by the model." + suffix
    criterion = "B score-priority guard with independently reported tail risk" if score_guard else "risk guard"
    return "candidate", f"Accepted the model's choice after checking the primary metric and {criterion}." + suffix


def _b_geometric_agreement(train_path, validation_path, parent, candidate, report, risk):
    from contest_baselines.B.geometric_pair import CONTRACT, consider

    checkpoint = candidate / "checkpoint.npz"
    alternative = candidate.parent / "ab-geometric-a1.npz"
    b = consider(train_path, validation_path, parent, checkpoint, alternative)
    symbols = [b.pop(name, None) for name in ("_truth", "_parent_values", "_agreement_values")]
    measured = {**report, "training_seconds": report["training_seconds"] + b["wall_seconds"]}
    if b["branch_selected"] != "agreement_a1":
        return measured, risk, b, None
    truth, before, after = symbols
    new_risk = _summarize_risk("B", truth, before, after, [])
    full = {"rmse": b["agreement_RMSE"], "mae": float(abs(after - truth).mean())}
    measured.update(checkpoint_sha256=b["branch_checkpoint_sha256"], validation_after=full)
    measured["configuration"] = {**measured["configuration"], "geometric_agreement": b}
    os.replace(alternative, checkpoint)
    last_history = candidate / "history.jsonl"
    history = [json.loads(line) for line in last_history.read_text(encoding="utf-8").splitlines()]
    history[-1]["validation"] = full
    history[-1]["geometric_agreement"] = CONTRACT
    last_history.write_text("".join(json.dumps(line, allow_nan=False) + "\n" for line in history), encoding="utf-8")
    (candidate / "training.json").write_text(
        json.dumps(measured, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return measured, new_risk, b, {"kind": "score_priority", "metric": "rmse", "passes": True,
        "contract": CONTRACT, "near_failure_risk_policy": "reported_as_measured_not_a_promotion_veto"}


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
    train_path = Path(rnd.data.train_path)
    validation_path = Path(rnd.data.validation_path)
    context, projection = _experiment_context(parent_digest, train_path, validation_path)
    attempts = _read_attempts(state, rnd.dataset_key, rnd.round_index)
    recipe = _pick_recipe(rnd.dataset_key, history, attempts, context, projection)
    epochs, factor = RECIPES[recipe]
    learning_rate = base_lr * factor
    objective = OBJECTIVES.get(recipe, "baseline")
    forest_attempted, forest_reason, forest_contexts = False, None, []
    if rnd.dataset_key == "B":
        forest_contexts = _b_forest_contexts(state, rnd.round_index, history)
        forest_attempted, forest_reason = _b_forest_action(
            parent, history, attempts, forest_contexts, context, projection)
    candidate_dir = work / "candidate"
    paths = (train_path, validation_path, parent, candidate_dir)
    options = {"epochs": epochs, "learning_rate": learning_rate,
               "stage_id": rnd.stage_id or f"round-{rnd.round_index}", "objective": objective}
    if forest_attempted:
        options["bounded_forest"] = True
    report, risk = train_candidate_with_risk(rnd.dataset_key, *paths, **options)
    geometric, score_guard = None, None
    if rnd.dataset_key == "B":
        report, risk, geometric, score_guard = _b_geometric_agreement(
            train_path, validation_path, parent, candidate_dir, report, risk)
    _confirm_projection(report, projection, validation_path)
    if report["parent_checkpoint_sha256"] != parent_digest or report["final_steps"] <= report["initial_steps"]:
        raise HarnessError("CONTINUATION_NOT_VERIFIED")
    artifact_bytes = sum(path.stat().st_size for path in candidate_dir.iterdir() if path.is_file())
    if artifact_bytes > ARTIFACT_LIMIT:
        raise HarnessError("ARTIFACT_TOO_LARGE")

    hypothesis = f"Recipe {recipe + 1} could improve {metric} without increasing the measured risk."
    change = f"Continued Adam from the supplied parent for {epochs} epoch(s) at learning rate {learning_rate}."
    change += OBJECTIVE_CHANGES.get(objective, "")
    if forest_attempted:
        change += " Added one training-only monotone vibration forest with fixed parent-MLP-relative R39 bounds."
    if score_guard is not None:
        hypothesis = "The fixed B geometric agreement model could improve equally weighted bearing RMSE and overall RMSE."
        change += " Fitted the auxiliary geometry model on current training only, with the supplied parent's raw MLP input and a fixed output agreement bound."
    configuration = {
        "dataset": rnd.dataset_key, "round": rnd.round_index, "metric": metric,
        "recipe": recipe, "experiment_context": context, "learning_rate": learning_rate, "epochs": epochs,
        "objective": objective, "projection_context": projection,
        "validation_risk": risk,
        "parent_checkpoint_sha256": parent_digest, "candidate_checkpoint_sha256": report["checkpoint_sha256"],
        "initial_steps": report["initial_steps"], "final_steps": report["final_steps"],
        "training_seconds": report["training_seconds"], "artifact_bytes": artifact_bytes,
    }
    if rnd.dataset_key == "A":
        configuration["a_reviewer"] = report["configuration"]["a_reviewer"]
    if rnd.dataset_key == "B":
        configuration["recipe_policy"] = "lifetime_phase_then_untried_single_epoch"
        configuration.update(b_forest_attempted=forest_attempted, b_forest_action_reason=forest_reason,
                             b_forest=report["configuration"]["bounded_forest"],
                             geometric_agreement=geometric)
        if score_guard is not None:
            configuration["selection_guard"] = score_guard
    if rnd.dataset_key == "C" and "residual" in report["configuration"]:
        configuration["residual"] = report["configuration"]["residual"]
    submission = rnd.submit_candidate(
        candidate_dir, hypothesis=hypothesis, change_summary=change, configuration=configuration,
        seed=report["seed"], checkpoint_paths=["checkpoint.npz"], predict_argv=PREDICT_ARGV,
    )
    parent_summary = rnd.frame.get("current_validation")
    candidate_summary = submission.get("summary")
    parent_value = _metric(parent_summary, metric)
    candidate_value = _metric(candidate_summary, metric)
    if rnd.dataset_key == "C":
        _check_nasa(risk, parent_summary, candidate_summary)
    if parent_value is not None and (parent_value < 0 or (direction == "higher" and parent_value > 1)):
        parent_value = None
    if candidate_value is not None and (candidate_value < 0 or (direction == "higher" and candidate_value > 1)):
        candidate_value = None
    evidence = {
        "dataset": rnd.dataset_key, "round": rnd.round_index, "metric": metric, "direction": direction,
        "parent_value": parent_value, "candidate_value": candidate_value,
        "risk_passes": risk["evaluated"] and risk["passes"], "risk_evaluated": risk["evaluated"],
        "risk_guard": risk["guard"],
        "nasa_checked": risk.get("nasa", {}).get("evaluated", False),
        "experiment": {"recipe": recipe, "epochs": epochs, "learning_rate": learning_rate,
                       "objective": configuration["objective"]},
        "history": _history_context(history),
    }
    if score_guard is not None:
        evidence["selection_guard"] = score_guard
        evidence["near_failure_p90"] = {name: risk.get(name) for name in ("parent_p90", "candidate_p90")}
        evidence["b_equal_bearing_gains"] = {
            name: item["signed_equal_bearing_improvement"] for name, item in geometric["validation_halves"].items()
        }
    if os.environ.get("XUHENG_INCLUDE_STRATEGY_HINT") == "1":
        evidence["strategy_hint"] = review_hint(rnd.dataset_key, evidence["risk_passes"])
    receipt = rnd.model(
        compact_message(evidence), max_tokens=min(64, rnd.max_output_tokens), temperature=0,
        enable_thinking=False, response_format={"type": "json_object"},
    )
    choices = receipt.response.get("choices")
    first_choice = choices[0] if isinstance(choices, list) and choices else None
    finish_reason = first_choice.get("finish_reason") if isinstance(first_choice, dict) else None
    advice = _response(receipt.text) if finish_reason == "stop" else {}
    selection, reason = _select(advice, parent_value, candidate_value, direction, risk, score_guard)
    policy = {"dataset_key": rnd.dataset_key, "round_index": rnd.round_index,
              "attempts": [*attempts[-9:], {"context": context, "recipe": recipe,
                                          "projection_context": projection}]}
    if rnd.dataset_key == "B":
        if forest_attempted:
            forest_contexts = [*forest_contexts, context]
        policy["b_forest_contexts"] = list(dict.fromkeys(forest_contexts))[-10:]
    (state / "policy.json").write_text(json.dumps(policy) + "\n", encoding="utf-8")
    rnd.save_state(state)

    usage = receipt.response.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    final_configuration = {
        **configuration, "parent_value": parent_value, "candidate_value": candidate_value,
        "selection": selection, "model_recommendation": advice.get("selection"),
        "model_reply_valid": bool(advice),
        "model_finish_reason": finish_reason[:32] if isinstance(finish_reason, str) else None,
        "model_usage": {key: _number(usage.get(key)) for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
    }
    selected = submission["artifact_id"] if selection == "candidate" else rnd.parent.artifact_id
    record_round(rnd.dataset_key, rnd.round_index, final_configuration, risk["evaluated"], evidence["risk_passes"])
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
