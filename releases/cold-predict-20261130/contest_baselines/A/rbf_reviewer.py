"""Current-training-only selective RBF extension of the v7 gas reviewer."""

import numpy as np

if __package__:
    from .a_reviewer_core import META_KEY, _class_indices, _features
    from .paired_policy import choose_candidate
else:
    from a_reviewer_core import META_KEY, _class_indices, _features
    from paired_policy import choose_candidate


KEY = "source_rbf_reviewer_v1"
SEED = 74253
GROUPS = np.repeat(np.arange(4), 2).tolist() * 2
SLOTS = [0, 2, 3, 4, 5, 6, 7]
GAIN = ([.5] * 4, [2.] * 4, [.5, .8, 1.25, 2.], [2., 1.25, .8, .5])
SOURCE_QUANTILES = (.99, .995, .999, 1.)
_compiled_item = None


def route(probabilities, ethanol):
    return ((probabilities.argmax(axis=1) == ethanol)
            & ((probabilities == probabilities[:, ethanol, None]).sum(axis=1) == 1))


def views(x, scale, seed):
    yield x
    shaping = x.reshape(len(x), 16, 8)
    for gain in GAIN:
        moved = shaping.copy()
        moved[:, :, SLOTS] *= np.asarray(gain)[GROUPS][None, :, None]
        yield moved.reshape(x.shape)
    random = np.random.default_rng(seed)
    yield (shaping + .14 * scale * random.normal(size=shaping.shape)).reshape(x.shape)
    missing = shaping.copy()
    missing[np.arange(len(x)), random.integers(0, 16, len(x)), :] = 0.
    yield missing.reshape(x.shape)


def score(payload, current):
    global _compiled_item
    if _compiled_item is None or _compiled_item[0] is not payload:
        arrays = {key: np.asarray(payload[key], dtype=int if key == "feature_indices" else float)
                  for key in ("floor", "feature_indices", "mean", "scale", "support", "dual")}
        d = arrays["feature_indices"].size
        n = arrays["dual"].size
        if (payload.get("version") != 1 or not all(np.isfinite(a).all() for a in arrays.values())
                or arrays["floor"].shape != (16, 8) or (arrays["floor"] <= 0).any()
                or not 1 <= d <= 160 or len(np.unique(arrays["feature_indices"])) != d
                or (arrays["feature_indices"] < 0).any() or (arrays["feature_indices"] >= 160).any()
                or arrays["mean"].shape != (d,) or arrays["scale"].shape != (d,)
                or (arrays["scale"] <= 0).any() or not n or arrays["support"].shape != (n, d)
                or arrays["dual"].shape != (n,)
                or payload.get("gamma") != 1. / d
                or not np.isfinite(payload.get("threshold", np.nan))
                or not np.isfinite(payload.get("intercept", np.nan))):
            raise ValueError("invalid A RBF reviewer state")
        _compiled_item = payload, arrays, (arrays["support"]**2).sum(axis=1)
    _, a, support_norm = _compiled_item
    features = _features(current, a["floor"])[:, a["feature_indices"]]
    scaled = (features - a["mean"]) / a["scale"]
    dist = np.maximum(0., (scaled*scaled).sum(axis=1)[:, None] + support_norm[None, :]
                      - 2.*(scaled @ a["support"].T))
    return np.exp(-payload["gamma"] * dist) @ a["dual"] + payload["intercept"]


def predict(payload, x, native, original, classes):
    ethanol, acetaldehyde = _class_indices(classes)
    eligible = np.flatnonzero(route(native, ethanol) & route(original, ethanol))
    if not eligible.size:
        return original
    scores = score(payload, x[eligible])
    selected = eligible[np.isfinite(scores) & (scores > 0.) & (scores >= payload["threshold"])]
    if not len(selected):
        return original
    result = original.copy()
    result[selected, ethanol], result[selected, acetaldehyde] = (
        original[selected, acetaldehyde], original[selected, ethanol])
    return result


def score_first_pair(labels, baseline, reviewed, classes):
    """Keep the original route and supported-class guard, allowing a small ethanol trade-off."""
    passed, audit = choose_candidate(labels, baseline, reviewed, classes)
    if (audit["reason"] == "ethanol_recall_decrease"
            and audit["delta_macro_f1"] > 0.
            and all(drop <= .15 for drop in audit["supported_recall_drops"].values())):
        audit.update(choice="reviewed", reason="macro_f1_gain_with_measured_ethanol_tradeoff")
        passed = True
    return passed, audit


def select_threshold(payload, summaries, x, labels, native, original, classes):
    """Select one source-fitted threshold on even rows, confirm it on odd and all rows."""
    calibration = np.arange(len(labels)) % 2 == 0
    evaluation = ~calibration
    candidates = {
        q: {**payload, "threshold": summaries[str(q)]["threshold"]} for q in SOURCE_QUANTILES
    }
    outputs = {q: predict(head, x, native, original, classes) for q, head in candidates.items()}
    audit = {"protocol": "four_source_quantiles_even_cal_odd_confirmation",
             "cal_rows": int(calibration.sum()), "eval_rows": int(evaluation.sum()),
             "calibration_macro_f1": {}}
    chosen = 1.
    if (np.unique(labels[calibration]).size == len(classes)
            and np.unique(labels[evaluation]).size == len(classes)):
        for q, proposal in outputs.items():
            _, pair = choose_candidate(labels[calibration], original[calibration],
                                       proposal[calibration], classes)
            if pair["reviewed"] is not None:
                audit["calibration_macro_f1"][str(q)] = pair["reviewed"]["macro_f1_fixed_six"]
        if audit["calibration_macro_f1"]:
            chosen = max((q for q in SOURCE_QUANTILES if str(q) in audit["calibration_macro_f1"]),
                         key=lambda q: (audit["calibration_macro_f1"][str(q)], q))
    audit["chosen_on_calibration"] = chosen
    if chosen != 1.:
        _, held = choose_candidate(labels[evaluation], original[evaluation], outputs[chosen][evaluation], classes)
        _, strict_held = choose_candidate(labels[evaluation], original[evaluation], outputs[1.][evaluation], classes)
        held_score = held["reviewed"]["macro_f1_fixed_six"] if held["reviewed"] is not None else None
        strict_score = strict_held["reviewed"]["macro_f1_fixed_six"] if strict_held["reviewed"] is not None else None
        audit["evaluation"] = {"selected": held, "q1_control": strict_held}
        if held_score is None or strict_score is None or held_score < strict_score:
            chosen = 1.
    audit["confirmed_quantile"] = chosen
    return candidates[chosen], outputs[chosen], audit


def fit(model, x, y, classes, train_sha, original_fit, original_predict, *, epochs, learning_rate,
        batch_size, objective, augment=None):
    """Fit parameters on one source block and calibrate on a disjoint source block."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    ethanol, acetaldehyde = _class_indices(classes)
    counts = np.bincount(y, minlength=len(classes))
    info = {"contract": "current_source_minimum_one_eligible_acetaldehyde",
            "fit_source_sha256": train_sha, "enabled": False}
    if min(counts) < 6 or counts[ethanol] < 25 or counts[acetaldehyde] < 15:
        return None, {**info, "reason": "insufficient_source_class_support"}
    proper, cal = next(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, y))
    proper_x, proper_y = x[proper], y[proper]
    selected = (proper_y == ethanol) | (proper_y == acetaldehyde)
    pair_x, pair_y = proper_x[selected], proper_y[selected]
    original, original_audit = original_fit(proper_x, proper_y, classes, train_sha)
    if original is None:
        return None, {**info, "reason": "no_source_comparison_reviewer",
                      "baseline_fit_reason": original_audit.get("reason")}
    raw = proper_x.reshape(len(proper_x), 16, 8)
    scale = np.quantile(np.abs(raw), .75, axis=0)
    lower, middle = np.quantile(np.abs(raw), [.1, .5], axis=0)
    floor = np.maximum(np.maximum(lower, .01 * middle), 1e-12)
    fit_x = np.concatenate(list(views(pair_x, scale, SEED+811)))
    built = _features(fit_x, floor)
    good = np.flatnonzero(built.var(axis=0) > 1e-12)
    if not len(good):
        return None, {**info, "reason": "no_variable_rbf_features"}
    standard = StandardScaler().fit(built[:, good])
    features = standard.transform(built[:, good])
    labels = np.tile(pair_y == acetaldehyde, len(fit_x)//len(pair_x))
    gamma = 1. / len(good)
    predictor = SVC(C=1., kernel="rbf", gamma=gamma, class_weight="balanced", probability=False,
                    cache_size=32., max_iter=50_000).fit(features, labels)
    if predictor.fit_status_ != 0:
        return None, {**info, "reason": "source_svm_iteration_bound"}
    payload = {"version": 1, "floor": floor.tolist(), "feature_indices": good.tolist(),
               "mean": standard.mean_.tolist(), "scale": standard.scale_.tolist(),
               "support": predictor.support_vectors_.tolist(), "dual": predictor.dual_coef_[0].tolist(),
               "gamma": gamma, "intercept": float(predictor.intercept_[0]), "threshold": 0.}
    check = score(payload, fit_x[:64])
    if not np.allclose(check, predictor.decision_function(features[:64]), atol=1e-10, rtol=0.):
        return None, {**info, "reason": "source_svm_numeric_replay_mismatch"}

    model.meta.pop(META_KEY, None)
    model.meta.update(learning_rate=learning_rate, batch_size=batch_size)
    for epoch in range(epochs):
        if objective == "common_gain_js030":
            model.fit(proper_x, proper_y, 1, objective=objective, augmentation_epoch_offset=epoch)
        elif augment is None:
            model.fit(proper_x, proper_y, 1)
        else:
            data, labels = augment(proper_x, proper_y, epoch)
            model.fit(data, labels, 1)
    forwards, eligibility = [], []
    for changed in views(x[cal], scale, SEED+2819):
        native = model.predict(changed)
        old = original_predict(original, changed, native, classes)
        forwards.append(score(payload, changed))
        eligibility.append(route(native, ethanol) & route(old, ethanol))
    decision, route_mask = np.concatenate(forwards), np.concatenate(eligibility)
    rows = np.tile(cal, len(eligibility))
    negative = route_mask & (y[rows] != acetaldehyde)
    if not negative.any() or not np.isfinite(decision).all():
        return None, {**info, "reason": "no_source_negative_calibration"}
    # The small numerical cushion protects single-row evaluation at the fitted boundary.
    threshold = max(0., float(np.nextafter(decision[negative].max()+1e-10, np.inf)))
    chosen = route_mask & (decision >= threshold) & (decision > 0.)
    positive_support = int(len(np.unique(rows[chosen])))
    counts = {key: int((chosen & (y[rows] == k)).sum()) for k, key in enumerate(classes)}
    false = sum(value for key, value in counts.items() if key != classes[acetaldehyde])
    info.update({"fit_rows": len(proper), "calibration_rows": len(cal), "native_calibration_epochs": epochs,
                 "fit_rows_after_augmentation": len(fit_x), "support_vectors": len(predictor.support_vectors_),
                 "effective_dimensions": len(good), "threshold": threshold,
                 "source_actions_by_truth": counts, "source_distinct_acetaldehyde_repairs": positive_support,
                 "source_false_changes": false})
    if false or positive_support < 1:
        return None, {**info, "reason": "source_action_support_or_safety_failed"}
    thresholds = np.maximum(
        0., np.nextafter(np.quantile(decision[negative], SOURCE_QUANTILES, method="linear") + 1e-10, np.inf),
    )
    info["source_quantile_risk"] = {}
    for q, cut in zip(SOURCE_QUANTILES, thresholds, strict=True):
        actions = route_mask & (decision > 0.) & (decision >= cut)
        false_actions = actions & negative
        info["source_quantile_risk"][str(q)] = {
            "threshold": float(cut),
            "non_acetaldehyde_actions": int(false_actions.sum()),
            "non_acetaldehyde_distinct_rows": int(np.unique(rows[false_actions]).size),
            "actions_by_truth": dict(zip(classes, np.bincount(y[rows[actions]], minlength=len(classes)).tolist())),
        }
    payload["threshold"] = threshold
    return payload, {**info, "reason": "source_guard_passed"}
