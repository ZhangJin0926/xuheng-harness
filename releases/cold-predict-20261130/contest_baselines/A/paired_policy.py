"""Choose one fixed A candidate using a paired, validation-only comparison."""

import hashlib
import math

import numpy as np


def _measure(labels, scores, names):
    predicted = scores.argmax(axis=1)
    confusion = np.zeros((len(names), len(names)), dtype=np.int64)
    np.add.at(confusion, (labels, predicted), 1)
    support = confusion.sum(axis=1)
    correct = confusion.diagonal()
    denominator = support + confusion.sum(axis=0)
    f1 = math.fsum((2 * int(c) / int(n) if n else 0.0) for c, n in zip(correct, denominator, strict=True)) / len(names)
    return predicted, {
        "macro_f1_fixed_six": f1,
        "accuracy": float(correct.sum() / len(labels)),
        "class_correct": dict(zip(names, correct.tolist(), strict=True)),
        "confusion": confusion.tolist(),
        "full_score_sha256_le_float64": hashlib.sha256(np.ascontiguousarray(scores, dtype="<f8").tobytes()).hexdigest(),
    }


def choose_candidate(labels, native, reviewed, names):
    """Return whether to attach the fitted head, plus ordered paired evidence."""
    names = list(names)
    ethanol = names.index("Ethanol")
    acetaldehyde = names.index("Acetaldehyde")
    labels = np.asarray(labels)
    native = np.asarray(native)
    if len(names) != 6 or labels.ndim != 1 or not len(labels) or labels.dtype.kind not in "iu" or np.any(labels < 0) or np.any(labels >= 6):
        raise ValueError("invalid native validation labels")
    if native.shape != (len(labels), 6) or not np.all(np.isfinite(native)):
        raise ValueError("invalid native validation scores")
    native_label, raw = _measure(labels, native, names)
    support = np.bincount(labels, minlength=6)
    unique_ethanol = (native_label == ethanol) & (np.count_nonzero(native == native[:, ethanol, None], axis=1) == 1)
    result = {
        "choice": "native",
        "reason": None,
        "rows": len(labels),
        "class_order": names,
        "class_support": dict(zip(names, support.tolist(), strict=True)),
        "native": raw,
        "reviewed": None,
        "six_class_routes": None,
    }
    if reviewed is None or reviewed.shape != native.shape or not np.all(np.isfinite(reviewed)):
        result["reason"] = "no_valid_pair"
        return False, result
    reviewed_label, head = _measure(labels, reviewed, names)
    changed = native_label != reviewed_label
    if np.any(changed & (~unique_ethanol | (reviewed_label != acetaldehyde))):
        result["reason"] = "reviewer_route_contract_failed"
        return False, result
    expected = native.copy()
    expected[changed, ethanol] = native[changed, acetaldehyde]
    expected[changed, acetaldehyde] = native[changed, ethanol]
    if not np.array_equal(expected, reviewed):
        result["reason"] = "reviewer_score_contract_failed"
        return False, result
    result["reviewed"] = head
    result["six_class_routes"] = {
        name: {
            "native_argmax_ethanol": int(np.count_nonzero((labels == idx) & (native_label == ethanol))),
            "native_unique_ethanol": int(np.count_nonzero((labels == idx) & unique_ethanol)),
            "changed_from_ethanol_to_acetaldehyde": int(np.count_nonzero((labels == idx) & changed)),
            "retained_native_argmax_ethanol": int(np.count_nonzero((labels == idx) & (native_label == ethanol) & ~changed)),
        }
        for idx, name in enumerate(names)
    }
    result["new_ethanol_errors"] = result["six_class_routes"]["Ethanol"]["changed_from_ethanol_to_acetaldehyde"]
    result["new_untargeted_acetaldehyde_false_positives"] = sum(
        counts["changed_from_ethanol_to_acetaldehyde"]
        for name, counts in result["six_class_routes"].items() if name not in ("Ethanol", "Acetaldehyde")
    )
    result["delta_macro_f1"] = head["macro_f1_fixed_six"] - raw["macro_f1_fixed_six"]
    drops = {name: (raw["class_correct"][name] - head["class_correct"][name]) / int(support[idx])
             for idx, name in enumerate(names) if support[idx] >= 20}
    result["supported_recall_drops"] = drops
    if min(support) == 0 or support[ethanol] < 20 or support[acetaldehyde] < 20:
        result["reason"] = "insufficient_validation_classes"
    elif result["new_ethanol_errors"]:
        result["reason"] = "ethanol_recall_decrease"
    elif any(drop > 0.15 for name, drop in drops.items() if name != "Ethanol"):
        result["reason"] = "other_class_recall_guard"
    elif result["delta_macro_f1"] <= 0:
        result["reason"] = "no_strict_macro_f1_gain"
    else:
        result.update(choice="reviewed", reason="strict_gain_and_risk_pass")
    return result["choice"] == "reviewed", result
