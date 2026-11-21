"""Bridge the competition round protocol and the corresponding CPU baseline."""

from functools import lru_cache
from importlib import import_module
from math import nextafter
from pathlib import Path
from stat import S_ISREG


_TASKS = {"A": "classification", "B": "regression", "C": "regression"}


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
) -> dict:
    """Resume from the supplied parent and record the actual before/after metrics."""
    baseline = _baseline_module(dataset_key, "train")
    return baseline.train_run(
        dataset_key,
        train_path,
        validation_path,
        candidate_dir,
        resume=Path(parent_checkpoint),
        epochs=epochs,
        learning_rate=learning_rate,
        stage_id=stage_id,
    )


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
