"""Bridge the competition round protocol and the corresponding CPU baseline."""

from functools import lru_cache
from importlib import import_module
from math import nextafter
from pathlib import Path
from stat import S_ISREG

import numpy as np


_TASKS = {"A": "classification", "B": "regression", "C": "regression"}
_OBJECTIVES = {"A": "sensor_gain", "B": "phase_balanced", "C": "near_aware"}
_A_CONSISTENCY = "common_gain_js030"
_RUL_GUARDS = {"B": (120.0, 0.0), "C": (30.0, 5.0)}
_MIN_GROUP_SIZE = 20


def _baseline_module(dataset_key: str, name: str):
    if dataset_key not in _TASKS:
        raise ValueError(f"Unknown contest dataset: {dataset_key!r}")
    return import_module(f"contest_baselines.{dataset_key}.{name}")


def train_candidate(
    dataset_key: str,
    train_path: Path,
    validation_path: Path,
    parent_checkpoint: Path,
    candidate_dir: Path,
    *,
    epochs: int,
    learning_rate: float,
    stage_id: str,
    objective: str = "baseline",
) -> dict:
    """Resume from the supplied parent and record the actual before/after metrics."""
    baseline = _baseline_module(dataset_key, "train")
    if dataset_key == "A" and objective == _A_CONSISTENCY:
        options = {"objective": objective}
    elif objective == "baseline":
        options = {}
    elif objective == _OBJECTIVES[dataset_key]:
        options = {objective: True}
    else:
        raise ValueError("Unsupported training objective for this dataset")
    return baseline.train_run(
        dataset_key,
        train_path,
        validation_path,
        candidate_dir,
        resume=Path(parent_checkpoint),
        epochs=epochs,
        learning_rate=learning_rate,
        stage_id=stage_id,
        **options,
    )


def validation_risk(dataset_key, validation_path, parent_checkpoint, candidate_checkpoint):
    """Compare safety slices on the same public validation rows without fitting either model."""
    loader = _baseline_module(dataset_key, "model").Model
    parent = loader.load(parent_checkpoint)
    candidate = loader.load(candidate_checkpoint)
    read_dataset = _baseline_module(dataset_key, "data").read_dataset
    validation = read_dataset(validation_path, _TASKS[dataset_key], parent.meta["classes"], parent.meta["paths"])
    return _summarize_risk(dataset_key, validation["y"], parent.predict(validation["x"]),
                           candidate.predict(validation["x"]), parent.meta["classes"])


def _summarize_risk(dataset_key, labels, before, after, names):
    if dataset_key == "A":
        parent_labels = before.argmax(axis=1)
        candidate_labels = after.argmax(axis=1)
        classes = []
        for index, name in enumerate(names):
            mask = labels == index
            count = int(mask.sum())
            classes.append({
                "class": name, "support": count,
                "parent_recall": float(np.mean(parent_labels[mask] == index)) if count else None,
                "candidate_recall": float(np.mean(candidate_labels[mask] == index)) if count else None,
            })
        supported = [row for row in classes if row["support"] >= _MIN_GROUP_SIZE]
        regressions = [row for row in supported if row["parent_recall"] - row["candidate_recall"] > 0.15]
        return {"passes": not regressions, "evaluated": bool(supported), "guard": "class_recall", "classes": classes}

    near_limit, absolute_tolerance = _RUL_GUARDS[dataset_key]
    mask = labels <= near_limit
    count = int(mask.sum())
    result = {"passes": True, "evaluated": count >= _MIN_GROUP_SIZE, "guard": "near_failure_overestimate_p90",
              "near_failure_limit": near_limit, "support": count}
    if count >= _MIN_GROUP_SIZE:
        parent_tail = float(np.quantile(np.maximum(before[mask] - labels[mask], 0), 0.9))
        candidate_tail = float(np.quantile(np.maximum(after[mask] - labels[mask], 0), 0.9))
        tolerance = 0.0 if dataset_key == "B" else max(absolute_tolerance, 0.15 * parent_tail)
        result.update(passes=candidate_tail <= nextafter(parent_tail + tolerance, float("inf")),
                      parent_p90=parent_tail, candidate_p90=candidate_tail, tolerance=tolerance)
    return result


@lru_cache(maxsize=4)
def _prediction_model(dataset_key: str, checkpoint: Path, _file_identity: tuple[int, ...]):
    """Reuse a decoded checkpoint until the file changes."""
    baseline = _baseline_module(dataset_key, "model")
    model = baseline.Model.load(checkpoint)
    if model.meta.get("profile") != dataset_key or model.meta["task"] != _TASKS[dataset_key]:
        raise ValueError(f"Checkpoint does not belong to contest dataset {dataset_key}")
    if dataset_key == "B" and model.meta.get("target_unit") != "minutes":
        raise ValueError("Dataset B requires the remaining-life model in minutes")
    return model


def predict_inputs(dataset_key: str, checkpoint: Path, inputs: dict) -> list | dict:
    """Predict one sample and return the inner value for an SDK response."""
    baseline = _baseline_module(dataset_key, "predict")
    path = Path(checkpoint).absolute()
    state = path.stat(follow_symlinks=False)
    if not S_ISREG(state.st_mode):
        raise ValueError("Checkpoint must be a regular file")
    file_identity = (state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns)
    model = _prediction_model(dataset_key, path, file_identity)
    outputs = baseline.predict(model, inputs)["outputs"]
    if dataset_key == "A":
        # The SDK requires a unique winner. Keep the first class in baseline order on an exact tie.
        winner = max(outputs, key=lambda item: item["score"])
        for item in outputs:
            if item is not winner and item["score"] == winner["score"]:
                item["score"] = nextafter(item["score"], 0.0)
    return outputs
