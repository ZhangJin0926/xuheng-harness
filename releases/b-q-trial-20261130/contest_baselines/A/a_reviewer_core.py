"""Train and apply a conservative A-task reviewer using only current-round input."""

import re
import warnings

import numpy as np


META_KEY = "a_round_logistic_reviewer_v1"
_VERSION = 1
_ETHANOL = "Ethanol"
_ACETALDEHYDE = "Acetaldehyde"
_CLASSES = {_ETHANOL, "Ethylene", "Ammonia", _ACETALDEHYDE, "Acetone", "Toluene"}
_FOLDS = 5
_INPUT_WIDTH = 128
_FEATURE_WIDTH = 160
_SHA256 = re.compile(r"(?:sha256:)?[0-9a-fA-F]{64}")


class _NumericalAbstention(Exception):
    """The reviewer could not fit or score a finite numeric model."""


def _class_indices(classes):
    if not isinstance(classes, (list, tuple)) or len(classes) != len(_CLASSES):
        raise ValueError("expected the six A-task classes")
    if any(not isinstance(label, str) for label in classes) or set(classes) != _CLASSES:
        raise ValueError("expected the six A-task classes")
    return classes.index(_ETHANOL), classes.index(_ACETALDEHYDE)


def _features(rows, floor):
    sensors = rows.reshape(-1, 16, 8)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        compressed = np.sign(sensors) * np.log1p(np.abs(sensors) / floor)
        slopes = np.concatenate(
            (np.diff(compressed[..., 2:5], axis=-1), np.diff(compressed[..., 5:8], axis=-1)),
            axis=-1,
        )
        dynamic = sensors[..., 2:]
        shape = np.sign(dynamic) * np.sqrt(np.abs(dynamic))
        length = np.maximum(np.linalg.norm(shape, axis=-1, keepdims=True), 1e-12)
        length = np.where(np.isfinite(length), length, np.nan)
        return np.column_stack((
            (shape / length).reshape(len(rows), 96),
            slopes.reshape(len(rows), 64),
        ))


def _logits(rows, floor, mean, scale, coefficient, intercept):
    features = _features(rows, floor)
    with np.errstate(invalid="ignore", over="ignore"):
        return np.sum(((features - mean) / scale) * coefficient, axis=1) + intercept


def fit_reviewer(x, y, classes, train_sha):
    """Return a JSON-serializable current-round reviewer and its source-only audit."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    audit = {
        "version": _VERSION,
        "train_sha256": train_sha if isinstance(train_sha, str) else None,
        "status": "abstained",
        "reason": None,
        "fit_attempts": 0,
        "fits_completed": 0,
        "outer_folds": [],
    }
    try:
        ethanol, acetaldehyde = _class_indices(classes)
        rows = np.asarray(x, dtype=np.float64)
        labels = np.asarray(y)
    except (TypeError, ValueError, OverflowError):
        audit["reason"] = "unsupported_inputs"
        return None, audit
    if (
        rows.ndim != 2 or rows.shape[1] != _INPUT_WIDTH or not np.all(np.isfinite(rows))
        or labels.shape != (len(rows),) or labels.dtype.kind not in "iu"
        or np.any(labels < 0) or np.any(labels >= len(classes))
        or not isinstance(train_sha, str) or not _SHA256.fullmatch(train_sha)
    ):
        audit["reason"] = "unsupported_inputs"
        return None, audit

    counts = [int(np.count_nonzero(labels == i)) for i in range(len(classes))]
    minimums = [_FOLDS] * len(classes)
    minimums[ethanol] = 25
    minimums[acetaldehyde] = 15
    audit["class_support"] = dict(zip(classes, counts))
    if any(count < minimum for count, minimum in zip(counts, minimums)):
        audit["reason"] = "insufficient_class_support"
        return None, audit

    fold_ids = np.empty(len(rows), dtype=np.int8)
    for label in range(len(classes)):
        # Preserve current projection order within each class, without reading metadata.
        for fold, indices in enumerate(np.array_split(np.flatnonzero(labels == label), _FOLDS)):
            fold_ids[indices] = fold
    positive = labels == acetaldehyde
    pair = (labels == ethanol) | positive

    def fit(allowed):
        audit["fit_attempts"] += 1
        source = np.abs(rows[allowed].reshape(-1, 16, 8))
        floor = np.maximum(np.quantile(source, 0.1, axis=0), np.median(source, axis=0) * 0.01)
        floor = np.maximum(floor, 1e-12)
        if not np.all(np.isfinite(floor)):
            raise _NumericalAbstention
        selected = allowed & pair
        design = _features(rows[selected], floor)
        if not np.all(np.isfinite(design)):
            raise _NumericalAbstention
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            scaler = StandardScaler().fit(design)
            standardized = scaler.transform(design)
            if not np.all(np.isfinite(standardized)):
                raise _NumericalAbstention
            model = LogisticRegression(C=0.3, class_weight="balanced", max_iter=600)
            model.fit(standardized, positive[selected])
        coefficients = model.coef_[0]
        intercept = float(model.intercept_[0])
        if not (
            np.all(np.isfinite(scaler.mean_)) and np.all(np.isfinite(scaler.scale_))
            and np.all(scaler.scale_ > 0) and np.all(np.isfinite(coefficients))
            and np.isfinite(intercept)
        ):
            raise _NumericalAbstention
        audit["fits_completed"] += 1
        return floor, scaler.mean_, scaler.scale_, coefficients, intercept

    def score(mask, head):
        values = _logits(rows[mask], *head)
        if not np.all(np.isfinite(values)):
            raise _NumericalAbstention
        return values

    def threshold_above(maximum):
        threshold = float(np.nextafter(float(maximum), np.inf))
        if not np.isfinite(threshold):
            raise _NumericalAbstention
        return threshold

    outer_logits = np.empty(len(rows), dtype=np.float64)
    try:
        for outer in range(_FOLDS):
            test = fold_ids == outer
            inner_negative_maxima = []
            for inner in range(_FOLDS):
                if inner != outer:
                    inner_test = fold_ids == inner
                    inner_head = fit(~test & ~inner_test)
                    inner_negative_maxima.append(float(score(inner_test & ~positive, inner_head).max()))
            threshold = threshold_above(max(inner_negative_maxima))
            test_scores = score(test, fit(~test))
            outer_logits[test] = test_scores
            activated = test_scores >= threshold
            test_positive = positive[test]
            audit["outer_folds"].append({
                "fold": outer,
                "threshold": threshold,
                "positive_support": int(np.count_nonzero(test_positive)),
                "negative_support": int(np.count_nonzero(~test_positive)),
                "true_activations": int(np.count_nonzero(activated & test_positive)),
                "false_activations": int(np.count_nonzero(activated & ~test_positive)),
            })

        folds = audit["outer_folds"]
        true_activations = sum(fold["true_activations"] for fold in folds)
        false_activations = sum(fold["false_activations"] for fold in folds)
        covered_folds = sum(fold["true_activations"] > 0 for fold in folds)
        audit.update(
            held_out_true_activations=true_activations,
            held_out_false_activations=false_activations,
            positive_folds=covered_folds,
        )
        if false_activations or 5 * true_activations < counts[acetaldehyde] or covered_folds < 3:
            audit["reason"] = "source_gate_failed"
            return None, audit

        head = fit(np.ones(len(rows), dtype=bool))
        full_negative_maximum = float(score(~positive, head).max())
        outer_negative_maximum = float(outer_logits[~positive].max())
        threshold = threshold_above(max(full_negative_maximum, outer_negative_maximum))
    except ConvergenceWarning:
        audit["reason"] = "fit_did_not_converge"
        return None, audit
    except (_NumericalAbstention, FloatingPointError, OverflowError):
        audit["reason"] = "nonfinite_fit_or_scores"
        return None, audit

    floor, mean, scale, coefficient, intercept = head
    payload = {
        "version": _VERSION,
        "train_sha256": train_sha,
        "floor": floor.tolist(),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coefficient": coefficient.tolist(),
        "intercept": intercept,
        "threshold": threshold,
    }
    audit.update(
        status="fitted",
        outer_negative_logit_max=outer_negative_maximum,
        full_negative_logit_max=full_negative_maximum,
        threshold=threshold,
    )
    return payload, audit


def _validated_payload(payload):
    if (
        not isinstance(payload, dict) or type(payload.get("version")) is not int
        or payload["version"] != _VERSION
        or not isinstance(payload.get("train_sha256"), str)
        or not _SHA256.fullmatch(payload["train_sha256"])
    ):
        raise ValueError("invalid A reviewer version or training provenance")
    fields = (
        ("floor", (16, 8), True),
        ("mean", (_FEATURE_WIDTH,), False),
        ("scale", (_FEATURE_WIDTH,), True),
        ("coefficient", (_FEATURE_WIDTH,), False),
        ("intercept", (), False),
        ("threshold", (), False),
    )
    parameters = []
    for key, shape, positive in fields:
        values = np.asarray(payload.get(key))
        if (
            values.shape != shape or values.dtype.kind not in "fiu"
            or not np.all(np.isfinite(values)) or (positive and np.any(values <= 0))
        ):
            raise ValueError(f"invalid A reviewer {key}")
        parameters.append(values.astype(np.float64, copy=False))
    return parameters


def apply_reviewer(payload, x, probabilities, classes):
    """Swap the two existing softmax scores only on approved ethanol predictions."""
    if payload is None:
        return probabilities
    ethanol, acetaldehyde = _class_indices(classes)
    rows = np.asarray(x, dtype=np.float64)
    scores = np.asarray(probabilities)
    if (
        rows.ndim != 2 or rows.shape[1] != _INPUT_WIDTH or not np.all(np.isfinite(rows))
        or scores.shape != (len(rows), len(classes)) or scores.dtype.kind != "f"
        or not np.all(np.isfinite(scores))
    ):
        raise ValueError("invalid A reviewer input or scores")
    *parameters, threshold = _validated_payload(payload)
    eligible = np.flatnonzero(scores.argmax(axis=1) == ethanol)
    if eligible.size:
        ethanol_scores = scores[eligible, ethanol][:, None]
        unique = np.count_nonzero(scores[eligible] == ethanol_scores, axis=1) == 1
        eligible = eligible[unique]
    if not eligible.size:
        return probabilities
    review_logits = _logits(rows[eligible], *parameters)
    approved = eligible[np.isfinite(review_logits) & (review_logits >= threshold)]
    if not approved.size:
        return probabilities
    reviewed = scores.copy()
    reviewed[approved, ethanol] = scores[approved, acetaldehyde]
    reviewed[approved, acetaldehyde] = scores[approved, ethanol]
    return reviewed
