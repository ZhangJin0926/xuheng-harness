"""Fixed five-fold out-of-fold research probe for the A reviewer."""

import warnings

import numpy as np

if __package__:
    from .a_reviewer_core import META_KEY, _SHA256, _VERSION, _class_indices, _features, _logits, apply_reviewer
else:
    from a_reviewer_core import META_KEY, _SHA256, _VERSION, _class_indices, _features, _logits, apply_reviewer


__all__ = ["META_KEY", "fit_reviewer", "apply_reviewer"]
_FOLDS = 5
_SEEDS = (42, 7, 13, 2026, 99)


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
        # The reviewer is a binary Ethanol/Acetaldehyde model, so its OOF
        # calibration must stratify the pair task rather than all six classes.
        # One seed's maximum is a high-variance estimator of the negative tail;
        # the median over fixed repeats is stable and stays training-only.
        pair_indices = np.flatnonzero(pair)
        pair_positive = positive[pair_indices]
        thresholds, seed_audits, seed_scores = [], [], []
        for seed in _SEEDS:
            scores = np.full(len(pair_indices), np.nan, dtype=np.float64)
            splitter = StratifiedKFold(n_splits=_FOLDS, shuffle=True, random_state=seed)
            for train_positions, held_positions in splitter.split(pair_indices, pair_positive):
                scores[held_positions] = _logits(
                    rows[pair_indices[held_positions]], *fit(pair_indices[train_positions]))
            if not np.all(np.isfinite(scores)):
                raise FloatingPointError("invalid out-of-fold source logits")
            negative_maximum = float(scores[~pair_positive].max())
            seed_threshold = float(np.nextafter(negative_maximum, np.inf))
            if not np.isfinite(seed_threshold):
                raise FloatingPointError("invalid out-of-fold threshold")
            activated = scores >= seed_threshold
            seed_audits.append({
                "seed": seed,
                "negative_logit_max": negative_maximum,
                "threshold": seed_threshold,
                "true_activations": int(np.count_nonzero(activated & pair_positive)),
                "false_activations": int(np.count_nonzero(activated & ~pair_positive)),
            })
            thresholds.append(seed_threshold)
            seed_scores.append(scores)
        threshold = float(np.median(thresholds))
        if not np.isfinite(threshold):
            raise FloatingPointError("invalid out-of-fold threshold")
        for seed_audit, scores in zip(seed_audits, seed_scores, strict=True):
            activated = scores >= threshold
            seed_audit["at_deployed_threshold"] = {
                "threshold": threshold,
                "ethanol_activations": int(np.count_nonzero(activated & ~pair_positive)),
                "acetaldehyde_activations": int(np.count_nonzero(activated & pair_positive)),
            }
        first_seed = seed_audits[0]["at_deployed_threshold"]
        audit.update(
            oof_ethanol_logit_max=max(seed["negative_logit_max"] for seed in seed_audits),
            oof_ethanol_logit_maxima=[seed["negative_logit_max"] for seed in seed_audits],
            oof_thresholds=thresholds, threshold=threshold,
            oof_protocol="repeated_pair_stratified", oof_seeds=list(_SEEDS),
        )
        audit["oof"] = {
            "protocol": "first_seed_replay_at_median_threshold",
            "seed": _SEEDS[0],
            "class_support": {classes[ethanol]: counts[ethanol], classes[acetaldehyde]: counts[acetaldehyde]},
            "true_activations": first_seed["acetaldehyde_activations"],
            "false_activations": first_seed["ethanol_activations"],
            "negative_support": counts[ethanol],
            "all_seeds_zero_ethanol_at_deployed_threshold": all(
                seed["at_deployed_threshold"]["ethanol_activations"] == 0 for seed in seed_audits
            ),
            "seed_audits": seed_audits,
        }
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
    audit["threshold_origin"] = "median_of_next_float_above_oof_ethanol_max_per_seed"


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
