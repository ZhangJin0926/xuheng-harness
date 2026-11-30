"""Train or continue a CPU baseline from public train/validation JSONL only."""
import argparse
import hashlib
from datetime import datetime, timezone
import json
import math
import os
import platform
from pathlib import Path
import tempfile
import time

try:
    from .model import Model, checkpoint_digest, _THREADS
    from .data import read_dataset, sha256
except ImportError:
    from model import Model, checkpoint_digest, _THREADS
    from data import read_dataset, sha256
import numpy as np

if __package__:
    from .a_reviewer import META_KEY, apply_reviewer, fit_reviewer
    from .paired_policy import choose_candidate
    from .rbf_reviewer import (KEY as RBF_KEY, fit as fit_rbf, predict as predict_rbf,
                               score_first_pair, select_threshold)
else:
    from a_reviewer import META_KEY, apply_reviewer, fit_reviewer
    from paired_policy import choose_candidate
    from rbf_reviewer import (KEY as RBF_KEY, fit as fit_rbf, predict as predict_rbf,
                              score_first_pair, select_threshold)

ROOT = Path(__file__).resolve().parent


def metrics(model, data, *, predicted=None):
    if predicted is None:
        predicted = model.predict(data["x"])
    expected = data["y"]
    if model.meta["task"] == "classification":
        labels = predicted.argmax(axis=1)
        observed = sorted(set(expected.tolist()) | set(labels.tolist()))
        f1 = [2 * np.sum((labels == label) & (expected == label)) /
              (np.sum(labels == label) + np.sum(expected == label)) for label in observed]
        result = {"accuracy": float(np.mean(labels == expected)), "macro_f1": float(np.mean(f1))}
        if "SevereFault" in model.meta["classes"]:
            severe = model.meta["classes"].index("SevereFault")
            count = int(np.sum(expected == severe))
            result["severe_miss_rate"] = float(np.sum((expected == severe) & (labels != severe)) / count) if count else None
        return result
    error = predicted - expected
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2)))}


def _with_common_sensor_gain(features, labels, epoch):
    """Change absolute response magnitudes while preserving normalized steady responses."""
    if features.shape[1] != 128:
        raise ValueError("A sensor gain requires 16 consecutive groups of eight features")
    augmented = features.copy().reshape(-1, 16, 8)
    rng = np.random.default_rng(np.random.SeedSequence([20261122, 0, epoch]))
    gain = np.exp(rng.uniform(-math.log(2.0), math.log(2.0), (len(features), 1, 1)))
    augmented[:, :, :1] *= gain
    augmented[:, :, 2:] *= gain
    return np.concatenate((features, augmented.reshape(features.shape))), np.tile(labels, 2)


def train_run(profile, train_path, validation_path, output, *, resume=None, epochs=None,
              learning_rate=None, batch_size=None, seed=None, stage_id="baseline", label_provenance=None,
              sensor_gain=False, objective="plain", observe_validation=None):
    if objective not in ("plain", "common_gain_js030"):
        raise ValueError("unsupported A training objective")
    if sensor_gain and objective != "plain":
        raise ValueError("sensor_gain and a non-plain objective cannot be enabled together")
    if objective == "common_gain_js030" and resume is None:
        raise ValueError("common_gain_js030 must resume a supplied A parent checkpoint")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("output must be a new directory; previous rounds are never overwritten")
    config_path = Path(profile) if str(profile).endswith(".json") else ROOT / "configs" / (str(profile) + ".json")
    config_raw = config_path.read_bytes()
    config = json.loads(config_raw)
    if config.get("profile") not in ("A", "B", "C") or config.get("task") not in ("classification", "regression"):
        raise ValueError("unsupported baseline profile")
    if not isinstance(stage_id, str) or not stage_id.strip() or len(stage_id) > 128:
        raise ValueError("stage ID must be nonempty and bounded")
    provenance = None
    if config["profile"] == "B":
        if label_provenance is None:
            raise ValueError("B requires explicit label provenance; do not silently derive official health labels from RUL")
        raw = Path(label_provenance).read_bytes()
        declared = json.loads(raw)
        if not isinstance(declared, dict) or declared.get("status") not in ("draft", "approved") or not isinstance(declared.get("method"), str) or not declared["method"].strip():
            raise ValueError("label provenance requires status=draft|approved and a nonempty method")
        provenance = {"sha256": sha256(raw), "declared_status": declared["status"], "method": declared["method"]}
    classes = config.get("classes", [])
    train = read_dataset(train_path, config["task"], classes)
    reviewer, reviewer_audit = None, None
    rbf, rbf_audit, rbf_seconds = None, None, 0.
    if config["profile"] == "A" and resume:
        reviewer_started = time.monotonic()
        reviewer, reviewer_audit = fit_reviewer(train["x"], train["y"], classes, train["sha256"])
        reviewer_audit["fit_wall_seconds"] = time.monotonic() - reviewer_started
        reviewer_audit["source_fitted"] = reviewer is not None
        reviewer_audit["enabled"] = False
        reviewer_audit["frozen_payload_sha256_before_validation"] = (
            hashlib.sha256(json.dumps(reviewer, sort_keys=True, separators=(",", ":"), allow_nan=False)
                           .encode("utf-8")).hexdigest() if reviewer is not None else None
        )
        if reviewer is not None:
            started_rbf = time.monotonic()
            template = Model.load(resume)
            rbf, rbf_audit = fit_rbf(
                template, train["x"], train["y"], classes, train["sha256"], fit_reviewer, apply_reviewer,
                epochs=config["epochs"] if epochs is None else epochs,
                learning_rate=template.meta["learning_rate"] if learning_rate is None else learning_rate,
                batch_size=template.meta["batch_size"] if batch_size is None else batch_size,
                objective=objective, augment=_with_common_sensor_gain if sensor_gain else None,
            )
            rbf_seconds = time.monotonic() - started_rbf
            rbf_audit["fit_wall_seconds"] = rbf_seconds
            rbf_audit["source_head_payload_sha256"] = (
                hashlib.sha256(json.dumps(rbf, sort_keys=True, separators=(",", ":"), allow_nan=False)
                               .encode("utf-8")).hexdigest() if rbf is not None else None
            )
    validation = read_dataset(validation_path, config["task"], classes, train["paths"])
    if set(train["ids"]) & set(validation["ids"]):
        raise ValueError("training and validation sample IDs overlap")
    parent = checkpoint_digest(resume) if resume else None
    model = Model.load(resume) if resume else Model(config["task"], train["paths"], classes,
        train["x"], train["y"], hidden=config["hidden"], seed=config["seed"] if seed is None else seed,
        learning_rate=config["learning_rate"], batch_size=config["batch_size"])
    if (model.meta["task"] != config["task"] or model.meta["paths"] != train["paths"] or model.meta["classes"] != classes
            or (resume and model.meta.get("profile") != config["profile"])):
        raise ValueError("checkpoint task, profile, feature schema or classes do not match")
    if resume and seed is not None and seed != model.meta["seed"]:
        raise ValueError("resume must preserve the checkpoint's random seed")
    if resume and config["hidden"] != model.meta["hidden"]:
        raise ValueError("resume hidden width must match checkpoint; changing the profile does not migrate weights")
    if resume and config["seed"] != model.meta["seed"]:
        raise ValueError("resume profile must preserve the checkpoint's random seed")
    model.meta["profile"] = config["profile"]
    if learning_rate is not None:
        model.meta["learning_rate"] = learning_rate
    if batch_size is not None:
        model.meta["batch_size"] = batch_size
    model.validate()
    count = config["epochs"] if epochs is None else epochs
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("epochs must be in 1..10000")
    initial_steps, initial_epochs = model.meta["steps"], model.meta["epochs"]
    if observe_validation is not None and (not callable(observe_validation) or not resume or config["profile"] != "A"):
        raise ValueError("Validation reuse requires a resumed A checkpoint and an observer")
    prediction_before = model.predict(validation["x"]) if observe_validation is not None else None
    validation_before = metrics(model, validation, predicted=prediction_before)
    if reviewer_audit is not None:
        reviewer_audit["parent_had_reviewer"] = META_KEY in model.meta
        model.meta.pop(META_KEY, None)
    started = time.monotonic()
    records = []
    for epoch in range(count):
        x, y = train["x"], train["y"]
        if objective == "common_gain_js030":
            loss = model.fit(x, y, 1, objective=objective, augmentation_epoch_offset=epoch)[0]
        else:
            if sensor_gain:
                x, y = _with_common_sensor_gain(x, y, epoch)
            loss = model.fit(x, y, 1)[0]
        record = {"epoch": model.meta["epochs"], "step": model.meta["steps"], "loss": loss}
        if observe_validation is None or epoch < count - 1:
            record["validation"] = metrics(model, validation)
        records.append(record)
    duration = time.monotonic() - started
    if not records:
        raise ValueError("at least one training epoch is required")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".baseline-", dir=output.parent) as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir(mode=0o700)
        checkpoint = staging / "checkpoint.npz"
        model.save(checkpoint)
        if observe_validation is not None or reviewer_audit is not None:
            # Measure the exact persisted candidate on the same projection used for risk.
            evaluation_start = time.monotonic()
            persisted = Model.load(checkpoint)
            prediction_after = persisted.predict(validation["x"])
            if reviewer_audit is not None:
                reviewed = None if reviewer is None else apply_reviewer(
                    reviewer, validation["x"], prediction_after, classes,
                )
                use_head, pair = choose_candidate(validation["y"], prediction_after, reviewed, classes)
                pair["native_persisted_checkpoint_sha256"] = checkpoint_digest(checkpoint)
                if use_head:
                    # Preserve the native candidate until the reviewed checkpoint passes readback.
                    with_head = staging / "reviewed.npz"
                    persisted.meta[META_KEY] = reviewer
                    persisted.save(with_head)
                    reviewed_checkpoint = Model.load(with_head)
                    reviewed_prediction = reviewed_checkpoint.predict(validation["x"])
                    if np.array_equal(reviewed_prediction, reviewed):
                        os.replace(with_head, checkpoint)
                        persisted, prediction_after = reviewed_checkpoint, reviewed_prediction
                    else:
                        with_head.unlink()
                        use_head = False
                        pair.update(choice="native", reason="reviewed_persistence_mismatch")
                if rbf_audit is not None:
                    reviewer_audit["rbf"] = rbf_audit
                    if use_head and rbf is not None:
                        # The inherited v7 reviewer must keep priority for its decisions.
                        original_prediction = prediction_after
                        # Native scores are retained separately, so compare routing and results to the exact v7 output.
                        native_meta = persisted.meta.pop(META_KEY)
                        native_prediction = persisted.predict(validation["x"])
                        persisted.meta[META_KEY] = native_meta
                        selected_rbf, additional, selection = select_threshold(
                            rbf, rbf_audit["source_quantile_risk"], validation["x"], validation["y"],
                            native_prediction, original_prediction, classes,
                        )
                        selected_q = selection["confirmed_quantile"]
                        allow, comparison = score_first_pair(validation["y"], original_prediction, additional, classes)
                        if selected_q != 1.:
                            strict_prediction = predict_rbf(rbf, validation["x"], native_prediction, original_prediction, classes)
                            _, strict_pair = choose_candidate(
                                validation["y"], original_prediction, strict_prediction, classes,
                            )
                            selection["whole_batch_comparison"] = {"proposed": comparison, "q1_control": strict_pair}
                            if not allow or (comparison["reviewed"]["macro_f1_fixed_six"]
                                             < strict_pair["reviewed"]["macro_f1_fixed_six"]):
                                selected_q, selected_rbf, additional = 1., rbf, strict_prediction
                                allow, comparison = choose_candidate(
                                    validation["y"], original_prediction, additional, classes,
                                )
                        selection["deployed_if_persisted_quantile"] = selected_q
                        rbf_audit["quantile_selection"] = selection
                        rbf_audit["selected_quantile_source_risk"] = rbf_audit["source_quantile_risk"][str(selected_q)]
                        routes = comparison.get("six_class_routes") or {}
                        false = sum(v["changed_from_ethanol_to_acetaldehyde"] for key, v in routes.items()
                                    if key != "Acetaldehyde")
                        rbf_audit["validation_pair_against_v7"] = comparison
                        rbf_audit["new_validation_negative_changes"] = false
                        if allow and (selected_q != 1. or not false):
                            total_pass, total = score_first_pair(
                                validation["y"], native_prediction, additional, classes,
                            )
                            if total_pass:
                                next_path = staging / "rbf.npz"
                                persisted.meta[META_KEY] = {**reviewer, RBF_KEY: selected_rbf}
                                persisted.save(next_path)
                                if next_path.stat().st_size <= 16 * 1024 * 1024:
                                    reread = Model.load(next_path)
                                    if np.array_equal(reread.predict(validation["x"]), additional):
                                        os.replace(next_path, checkpoint)
                                        persisted, prediction_after = reread, additional
                                        total["native_persisted_checkpoint_sha256"] = pair[
                                            "native_persisted_checkpoint_sha256"]
                                        reviewer_audit["v7_validation_pair"] = pair
                                        pair = total
                                        rbf_audit.update(enabled=True, decision="paired_six_class_improvement",
                                                         active_quantile=selected_q)
                                if not rbf_audit["enabled"]:
                                    next_path.unlink()
                                    persisted = Model.load(checkpoint)
                                    rbf_audit["decision"] = "rbf_persistence_or_size_rejected"
                        rbf_audit.setdefault("decision", "no_safe_strict_gain_over_v7")
                    else:
                        rbf_audit["decision"] = ("original_v7_reviewer_not_selected" if not use_head
                                                 else "retain_v7_without_source_accepted_rbf")
                reviewer_audit["enabled"] = use_head
                reviewer_audit["validation_pair"] = pair
                duration += reviewer_audit["fit_wall_seconds"] + rbf_seconds
            records[-1]["validation"] = metrics(persisted, validation, predicted=prediction_after)
            duration += time.monotonic() - evaluation_start
            if observe_validation is not None:
                observe_validation(validation["y"], prediction_before, prediction_after, classes)
        report = {"format": "contest.cpu-baseline-report.v1", "profile": config["profile"], "task": config["task"],
                  "purpose": "development_reference", "official_scoring_ready": False, "device": "cpu", "cpu_threads_requested": _THREADS,
                  "numpy_version": np.__version__, "python_version": platform.python_version(), "machine": platform.machine(), "stage_id": stage_id, "seed": model.meta["seed"],
                  "parameter_count": model.meta["parameter_count"], "input_features": len(model.meta["paths"]),
                  "train_rows": len(train["ids"]), "validation_rows": len(validation["ids"]),
                  "train_sha256": train["sha256"], "validation_sha256": validation["sha256"],
                  "profile_sha256": sha256(config_raw), "parent_checkpoint_sha256": parent,
                  "checkpoint_sha256": checkpoint_digest(checkpoint), "initial_steps": initial_steps,
                  "initial_epochs": initial_epochs, "final_steps": model.meta["steps"], "final_epochs": model.meta["epochs"],
                  "training_seconds": duration, "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                  "validation_before": validation_before, "validation_after": records[-1]["validation"],
                  "configuration": {"hidden": model.meta["hidden"], "activation": "tanh", "optimizer": "Adam",
                      "adam_beta1": .9, "adam_beta2": .999, "adam_epsilon": 1e-8, "gradient_clip_norm": 5.0,
                      "feature_clip": [-10.0, 10.0], "normalization": "initial_training_mean_std",
                      "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                      "requested_epochs": count, "classes": model.meta["classes"],
                      "objective": objective if objective != "plain" else ("sensor_gain" if sensor_gain else "baseline")},
                  "source_sha256": {name: sha256((ROOT / name).read_bytes()) for name in ("model.py", "data.py", "train.py", "predict.py")},
                  "label_provenance": provenance, "created_at": datetime.now(timezone.utc).isoformat()}
        if reviewer_audit is not None:
            report["configuration"]["a_reviewer"] = reviewer_audit
        if objective == "common_gain_js030":
            report["configuration"].update({"js_weight": .3, "source_pairs_per_step": 64,
                "source_views_per_epoch": 2 * len(train["ids"]),
                "gain_seed": [20261122, 0, "local_epoch_within_run"],
                "gain_range": [.5, 2.0], "normalized_steady_response_preserved": True})
        (staging / "training.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        with (staging / "history.jsonl").open("w") as stream:
            for record in records:
                stream.write(json.dumps({"stage_id": stage_id, "seed": model.meta["seed"], **record}, allow_nan=False) + "\n")
        os.replace(staging, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="A, B, C or explicit profile JSON")
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output", required=True)
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument("--resume", help="Previous round checkpoint; preserve weights, Adam, normalization and epoch")
    continuation.add_argument("--from-baseline", help="Official/reference starting checkpoint; identical continuation semantics")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stage-id", default="baseline")
    parser.add_argument("--objective", choices=("plain", "common_gain_js030"), default="plain")
    parser.add_argument("--label-provenance", help="Required for B: JSON with status and method; declared approval is not verified here")
    args = parser.parse_args()
    if args.epochs is not None and not 1 <= args.epochs <= 10000:
        parser.error("epochs must be in 1..10000")
    report = train_run(args.profile, args.train, args.validation, args.output, resume=args.resume or args.from_baseline,
        epochs=args.epochs, learning_rate=args.learning_rate, batch_size=args.batch_size, seed=args.seed,
        stage_id=args.stage_id, label_provenance=args.label_provenance, objective=args.objective)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
