"""Fixed five-fold out-of-fold research probe for the A reviewer."""

import warnings

import numpy as np

if __package__:
    from .a_reviewer_core import META_KEY, _SHA256, _VERSION, _class_indices, _features, _logits, apply_reviewer as _apply_v7
    from .rbf_reviewer import KEY, predict as _rbf_predict
else:
    from a_reviewer_core import META_KEY, _SHA256, _VERSION, _class_indices, _features, _logits, apply_reviewer as _apply_v7
    from rbf_reviewer import KEY, predict as _rbf_predict


__all__ = ["META_KEY", "fit_reviewer", "apply_reviewer"]
_FOLDS = 5


def fit_reviewer(x, y, classes, train_sha):
    """Fit from the current training projection and audit OOF and full-fit safety."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    audit = {
        "version": _VERSION,
        "protocol": "stratified_oof_paired_selection",
        "train_sha256": train_sha if isinstance(train_sha, str) else None,
        "status": "abstained",
        "reason": None,
        "fit_attempts": 0,
        "fits_completed": 0,
        "oof": None,
        "full_fit": None,
    }
    try:
        ethanol, acetaldehyde = _class_indices(classes)
        rows = np.asarray(x, dtype=np.float64)
        labels = np.asarray(y)
    except (TypeError, ValueError, OverflowError):
        audit["reason"] = "unsupported_inputs"
        return None, audit
    if (
        rows.ndim != 2 or rows.shape[1] != 128 or not np.all(np.isfinite(rows))
        or labels.shape != (len(rows),) or labels.dtype.kind not in "iu"
        or np.any(labels < 0) or np.any(labels >= len(classes))
        or not isinstance(train_sha, str) or not _SHA256.fullmatch(train_sha)
    ):
        audit["reason"] = "unsupported_inputs"
        return None, audit

    counts = [int(np.count_nonzero(labels == label)) for label in range(len(classes))]
    audit["class_support"] = dict(zip(classes, counts))
    if min(counts) < _FOLDS or counts[ethanol] < 25 or counts[acetaldehyde] < 15:
        audit["reason"] = "insufficient_class_support"
        return None, audit

    positive = labels == acetaldehyde
    pair = (labels == ethanol) | positive

    def fit(indices):
        audit["fit_attempts"] += 1
        source = np.abs(rows[indices].reshape(-1, 16, 8))
        floor = np.maximum(np.quantile(source, 0.1, axis=0), np.median(source, axis=0) * 0.01)
        floor = np.maximum(floor, 1e-12)
        if not np.all(np.isfinite(floor)):
            raise FloatingPointError("invalid source feature floor")
        selected = indices[pair[indices]]
        design = _features(rows[selected], floor)
        if not np.all(np.isfinite(design)):
            raise FloatingPointError("invalid source features")
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            scaler = StandardScaler().fit(design)
            standardized = scaler.transform(design)
            if not (
                np.all(np.isfinite(standardized)) and np.all(np.isfinite(scaler.mean_))
                and np.all(np.isfinite(scaler.scale_)) and np.all(scaler.scale_ > 0)
            ):
                raise FloatingPointError("invalid source feature standardization")
            model = LogisticRegression(C=0.3, class_weight="balanced", max_iter=600)
            model.fit(standardized, positive[selected])
        coefficients = model.coef_[0]
        intercept = float(model.intercept_[0])
        if not np.all(np.isfinite(coefficients)) or not np.isfinite(intercept):
            raise FloatingPointError("invalid source logistic weights")
        audit["fits_completed"] += 1
        return floor, scaler.mean_, scaler.scale_, coefficients, intercept

    def activation_audit(logits, threshold):
        if not np.all(np.isfinite(logits)):
            raise FloatingPointError("invalid source logits")
        activated = logits >= threshold
        class_activations = [
            int(np.count_nonzero(activated & (labels == label))) for label in range(len(classes))
        ]
        other_activations = [
            count for label, count in enumerate(class_activations)
            if label not in (ethanol, acetaldehyde)
        ]
        negative_support = len(labels) - counts[acetaldehyde]
        false_activations = sum(other_activations) + class_activations[ethanol]
        return {
            "class_support": audit["class_support"].copy(),
            "class_activations": dict(zip(classes, class_activations)),
            "true_activations": class_activations[acetaldehyde],
            "false_activations": false_activations,
            "negative_support": negative_support,
            "protection_passed": (
                class_activations[ethanol] == 0
                and all(count <= 1 for count in other_activations)
                and 100 * false_activations <= negative_support
            ),
        }

    try:
        splitter = StratifiedKFold(n_splits=_FOLDS, shuffle=True, random_state=42)
        oof_logits = np.empty(len(rows), dtype=np.float64)
        for train, held_out in splitter.split(rows, labels):
            oof_logits[held_out] = _logits(rows[held_out], *fit(train))
        if not np.all(np.isfinite(oof_logits)):
            raise FloatingPointError("invalid out-of-fold source logits")
        ethanol_maximum = float(oof_logits[labels == ethanol].max())
        threshold = float(np.nextafter(ethanol_maximum, np.inf))
        if not np.isfinite(threshold):
            raise FloatingPointError("invalid out-of-fold threshold")
        audit.update(oof_ethanol_logit_max=ethanol_maximum, threshold=threshold)
        audit["oof"] = activation_audit(oof_logits, threshold)
        oof_coverage_passed = 5 * audit["oof"]["true_activations"] >= counts[acetaldehyde]
        audit["oof"]["coverage_passed"] = oof_coverage_passed

        head = fit(np.arange(len(rows)))
        audit["full_fit"] = activation_audit(_logits(rows, *head), threshold)
    except ConvergenceWarning:
        audit["reason"] = "fit_did_not_converge"
        return None, audit
    except (FloatingPointError, OverflowError):
        audit["reason"] = "nonfinite_fit_or_scores"
        return None, audit

    audit["source_marginals_only"] = True
    audit["threshold_origin"] = "next_float_above_oof_ethanol_max"

    floor, mean, scale, coefficient, intercept = head
    audit["status"] = "fitted"
    return {
        "version": _VERSION,
        "train_sha256": train_sha,
        "floor": floor.tolist(),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coefficient": coefficient.tolist(),
        "intercept": intercept,
        "threshold": threshold,
    }, audit



def apply_reviewer(payload, x, probabilities, classes):
    """Preserve the v7 route and optionally review additional ethanol outputs."""
    original = _apply_v7(payload, x, probabilities, classes)
    if payload is not None and KEY in payload:
        return _rbf_predict(payload[KEY], x, probabilities, original, classes)
    return original
