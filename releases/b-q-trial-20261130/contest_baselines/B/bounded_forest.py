"""Fixed R08 log-RUL forest with R39 bounds, stored as numeric JSON.

No sample identity, training rows, sklearn object or executable serialization is
retained. A checkpoint chain can contain one forest; subsequent MLP continuation
uses that inherited forest and the current MLP prediction as its bound anchor.
"""
from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np


KEY = "bounded_forest"
_FORMAT = "contest.b-r08-r39.v1"
_ROUNDS = 220
_MAX_NODES = 61
_WIDTH = 31
_BLOCK_ROWS = 256
_MAX_NODE_VALUE = 1e9
_BANDS = ("band1_energy_0_2k", "band2_energy_2k_6k", "band3_energy_6k_12k")
_AMPLITUDE = ("peak", "peak_to_peak", "mean_abs")
_FREQUENCY = ("dominant_freq", "spectral_rms")
_SHAPE = ("crest_factor", "impulse_factor", "kurtosis", "margin_factor", "shape_factor", "skewness", "spectral_kurtosis")
_EXPECTED_CHANNEL = frozenset((*_BANDS, *_AMPLITUDE, *_FREQUENCY, *_SHAPE, "rms", "spectral_centroid"))
_SETTINGS = {
    "loss": "squared_error", "max_iter": _ROUNDS, "learning_rate": .06,
    "max_leaf_nodes": 31, "min_samples_leaf": 80, "l2_regularization": 2.,
    "early_stopping": False, "random_state": 42, "monotonic_cst": [-1] + [0] * 30,
}
_SPECIFICATION = {
    "input_width": 34, "adapted_width": _WIDTH,
    "channels": ["horizontal", "vertical"],
    "bands": list(_BANDS), "amplitude": list(_AMPLITUDE),
    "frequency": list(_FREQUENCY), "shape": list(_SHAPE),
    "rms_column": "log1p(mean(max(horizontal.rms,0),max(vertical.rms,0)))",
    "bands_formula": "log(energy_share+1e-6)-mean(log(energy_share+1e-6)); uniform shares if sum=0",
    "ratio_formula": "a=max(numerator,0);b=max(denominator,0);p=a/(a+b) or .5;log(p+1e-6)-log(1-p+1e-6)",
    "channel_order": "bands3,amplitude/rms3,frequency/spectral_centroid2,shape7",
    "combination": "rms_column,mean(horizontal15,vertical15),horizontal15-vertical15",
    "target": "log1p(RUL_minutes/120)",
    "inverse_target": "120*expm1(log_prediction)",
    "weight": "phase=[120,360,900],left; frequency_power=-.3; mean-normalized clipped [.65,1.8];+2*(RUL<=120 and RUL<parent_prediction)",
    "r08": "max(0,p+clip(projected-p,-180,60))",
    "r39": "clip(r08,p-min(60,.10*p),p+60*clip((p-120)/240,0,1))",
    "anchor": "current uncorrected MLP prediction; no identity or group routing",
}


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


_SPECIFICATION_TEXT = _canonical(_SPECIFICATION)
_SPECIFICATION_HASH = hashlib.sha256(_SPECIFICATION_TEXT.encode("utf-8")).hexdigest()
_SETTINGS_TEXT = _canonical(_SETTINGS)


@dataclass(frozen=True, slots=True)
class _Forest:
    paths: tuple
    columns: tuple
    bias: float
    roots: np.ndarray
    depth: int
    features: np.ndarray
    thresholds: np.ndarray
    left: np.ndarray
    right: np.ndarray
    values: np.ndarray


def _columns(model):
    meta = model.meta
    if meta.get("task") != "regression" or meta.get("profile") != "B" or meta.get("target_unit") != "minutes":
        raise ValueError("Bounded forest requires a B regression checkpoint in minutes")
    paths = meta.get("paths")
    if type(paths) is not list or len(paths) != 34 or len(set(paths)) != 34 or any(type(path) is not str for path in paths):
        raise ValueError("Expected the original B34 vibration feature paths")
    channels = {"horizontal": {}, "vertical": {}}
    try:
        for index, path in enumerate(paths):
            entries = json.loads(path)
            if (type(entries) is not list or len(entries) != 3
                    or any(type(entry) is not list or len(entry) != 2 or entry[0] != "key"
                           or type(entry[1]) is not str for entry in entries)
                    or entries[0] != ["key", "features"] or entries[1][1] not in channels):
                raise ValueError("Invalid B34 vibration feature path")
            channel, feature = entries[1][1], entries[2][1]
            if feature not in _EXPECTED_CHANNEL or feature in channels[channel]:
                raise ValueError("Unexpected or duplicate B vibration feature")
            channels[channel][feature] = index
    except (TypeError, KeyError, IndexError, RecursionError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid B34 vibration feature paths") from exc
    if any(set(columns) != _EXPECTED_CHANNEL for columns in channels.values()):
        raise ValueError("Expected matching B17 horizontal and vertical features")
    return tuple(channels.values())


def _path_hash(paths):
    return hashlib.sha256(_canonical(paths).encode("utf-8")).hexdigest()


def _matrix(x, width=34):
    result = np.asarray(x, dtype=np.float64)
    if result.ndim == 1:
        result = result.reshape(1, -1)
    if result.ndim != 2 or result.shape[1] != width or not np.isfinite(result).all():
        raise ValueError("Invalid B forest feature matrix")
    return result


def _ratio(first, second):
    a, b = np.maximum(first, 0.), np.maximum(second, 0.)
    p = np.divide(a, a + b, out=np.full_like(a, .5), where=a + b > 0)
    return np.log(p + 1e-6) - np.log(1 - p + 1e-6)


def _adapt(x, columns):
    channels = []
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for mapping in columns:
            energy = np.maximum(x[:, [mapping[key] for key in _BANDS]], 0.)
            total = energy.sum(axis=1, keepdims=True)
            shares = np.divide(energy, total, out=np.full_like(energy, 1 / 3), where=total > 0)
            logs = np.log(shares + 1e-6)
            composition = logs - logs.mean(axis=1, keepdims=True)
            amplitude = [_ratio(x[:, mapping[key]], x[:, mapping["rms"]]) for key in _AMPLITUDE]
            frequency = [_ratio(x[:, mapping[key]], x[:, mapping["spectral_centroid"]]) for key in _FREQUENCY]
            channels.append(np.column_stack((composition, *amplitude, *frequency, x[:, [mapping[key] for key in _SHAPE]])))
        horizontal, vertical = channels
        rms = np.maximum(x[:, [mapping["rms"] for mapping in columns]], 0.).mean(axis=1)
        result = np.column_stack((np.log1p(rms), .5 * (horizontal + vertical), horizontal - vertical))
    if result.shape != (len(x), _WIDTH) or not np.isfinite(result).all():
        raise ValueError("B forest adaptation produced nonfinite features")
    return result


def _weights(y, parent):
    phase = np.searchsorted((120., 360., 900.), y, side="left")
    count = np.bincount(phase, minlength=4)
    inverse = np.maximum(count / len(y), 1 / len(y)) ** -.3
    weight = inverse[phase]
    weight = np.clip(weight / weight.mean(), .65, 1.8)
    return weight + 2 * ((y <= 120.) & (y < parent))


def _number(value, name, maximum=math.inf):
    try:
        if type(value) in (int, float) and math.isfinite(value) and abs(value) <= maximum:
            return float(value)
    except OverflowError:
        pass
    raise ValueError("Invalid B forest " + name)


def _compile(model, payload):
    columns = _columns(model)
    fields = {"format", "paths_sha256", "feature_specification", "feature_specification_sha256", "settings", "bias", "trees"}
    if type(payload) is not dict or set(payload) != fields or payload["format"] != _FORMAT:
        raise ValueError("Invalid B forest metadata format")
    try:
        if (_canonical(payload["feature_specification"]) != _SPECIFICATION_TEXT
                or payload["feature_specification_sha256"] != _SPECIFICATION_HASH
                or _canonical(payload["settings"]) != _SETTINGS_TEXT
                or payload["paths_sha256"] != _path_hash(model.meta["paths"])):
            raise ValueError("B forest feature specification, settings or paths changed")
    except (TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("Invalid B forest feature specification") from exc
    bias = _number(payload["bias"], "bias", _MAX_NODE_VALUE)
    trees = payload["trees"]
    if type(trees) is not list or len(trees) != _ROUNDS:
        raise ValueError("Invalid B forest tree count")
    roots, features, thresholds, left, right, values = [], [], [], [], [], []
    maximum_depth = 0
    for tree in trees:
        if type(tree) is not list or not 1 <= len(tree) <= _MAX_NODES:
            raise ValueError("Invalid B forest tree size")
        start = len(features)
        roots.append(start)
        depths = [None] * len(tree)
        depths[0] = 0
        for index, node in enumerate(tree):
            if type(node) is not list or len(node) != 5 or depths[index] is None:
                raise ValueError("Invalid or unreachable B forest node")
            feature, threshold, lhs, rhs, value = node
            if any(type(part) is not int for part in (feature, lhs, rhs)):
                raise ValueError("Invalid B forest indices")
            threshold = _number(threshold, "threshold")
            value = _number(value, "leaf value", _MAX_NODE_VALUE)
            if feature == -1:
                if lhs != 0 or rhs != 0 or threshold != 0:
                    raise ValueError("Invalid B forest leaf")
                feature, lhs, rhs = 0, index, index
            else:
                if not (0 <= feature < _WIDTH and index < lhs < len(tree)
                        and index < rhs < len(tree) and lhs != rhs
                        and depths[lhs] is None and depths[rhs] is None and value == 0):
                    raise ValueError("Invalid, cyclic or shared B forest branch")
                depths[lhs] = depths[rhs] = depths[index] + 1
                maximum_depth = max(maximum_depth, depths[lhs])
            features.append(feature)
            thresholds.append(threshold)
            left.append(start + lhs)
            right.append(start + rhs)
            values.append(value)
    return _Forest(tuple(model.meta["paths"]), columns, bias,
                   np.asarray(roots, dtype=np.intp), maximum_depth,
                   np.asarray(features, dtype=np.intp), np.asarray(thresholds),
                   np.asarray(left, dtype=np.intp), np.asarray(right, dtype=np.intp), np.asarray(values))


def validate_bounded_forest(model):
    """Reject malformed payloads and refresh this model's numerical forest cache."""
    if KEY in model.meta:
        payload = model.meta[KEY]
        model._bounded_forest_cache = (payload, _compile(model, payload))
    elif hasattr(model, "_bounded_forest_cache"):
        del model._bounded_forest_cache


def fit_bounded_forest(model, x, y):
    """Fit once from authorized training features/labels; return JSON-safe numbers."""
    if KEY in model.meta:
        raise ValueError("An inherited B forest must not be refitted or stacked")
    columns = _columns(model)
    features = _matrix(x)
    labels = np.asarray(y, dtype=np.float64)
    if not len(features) or labels.shape != (len(features),) or not np.isfinite(labels).all() or np.any(labels < 0):
        raise ValueError("Invalid B forest training labels")
    base = np.asarray(model.predict(features), dtype=np.float64)
    if base.shape != labels.shape or not np.isfinite(base).all() or np.any(base < 0):
        raise ValueError("Invalid uncorrected B predictions")
    import sklearn
    from sklearn.ensemble import HistGradientBoostingRegressor
    if sklearn.__version__ != "1.7.2":
        raise RuntimeError("B forest training requires scikit-learn 1.7.2")
    estimator = HistGradientBoostingRegressor(**_SETTINGS)
    estimator.fit(_adapt(features, columns), np.log1p(labels / 120.), sample_weight=_weights(labels, base))
    trees = []
    if estimator.n_iter_ != _ROUNDS:
        raise ValueError("B forest did not fit the fixed 220 rounds")
    for stage in estimator._predictors:
        if len(stage) != 1:
            raise ValueError("Expected one B forest tree per iteration")
        tree = []
        for node in stage[0].nodes:
            if node["is_leaf"]:
                tree.append([-1, 0., 0, 0, float(node["value"])])
            else:
                if node["is_categorical"]:
                    raise ValueError("B forest only supports numeric splits")
                tree.append([int(node["feature_idx"]), float(node["num_threshold"]),
                             int(node["left"]), int(node["right"]), 0.])
        trees.append(tree)
    payload = {
        "format": _FORMAT, "paths_sha256": _path_hash(model.meta["paths"]),
        "feature_specification": json.loads(_SPECIFICATION_TEXT),
        "feature_specification_sha256": _SPECIFICATION_HASH,
        "settings": json.loads(_SETTINGS_TEXT),
        "bias": float(estimator._baseline_prediction.item()), "trees": trees,
    }
    _compile(model, payload)
    return payload


def _estimate(transformed, forest):
    estimates = np.empty(len(transformed), dtype=np.float64)
    for start in range(0, len(transformed), _BLOCK_ROWS):
        block = transformed[start:start + _BLOCK_ROWS]
        rows = np.arange(len(block))[:, None]
        positions = np.broadcast_to(forest.roots, (len(block), len(forest.roots)))
        for _ in range(forest.depth):
            smaller = block[rows, forest.features[positions]] <= forest.thresholds[positions]
            positions = np.where(smaller, forest.left[positions], forest.right[positions])
        terms = np.empty((len(block), len(forest.roots) + 1), dtype=np.float64)
        terms[:, 0] = forest.bias
        terms[:, 1:] = forest.values[positions]
        # Preserve sklearn's bias-then-tree order rather than an unordered sum.
        np.add.accumulate(terms, axis=1, out=terms)
        estimates[start:start + len(block)] = terms[:, -1]
    return estimates


def forest_prediction(model, x, base):
    """Return the final R08+R39 prediction, anchored to the current MLP base."""
    features = _matrix(x)
    original = np.asarray(base, dtype=np.float64)
    if original.shape != (len(features),) or not np.isfinite(original).all() or np.any(original < 0):
        raise ValueError("Invalid B forest base predictions")
    if KEY not in model.meta:
        return original
    payload = model.meta[KEY]
    cache = getattr(model, "_bounded_forest_cache", None)
    if cache is None or cache[0] is not payload or cache[1].paths != tuple(model.meta["paths"]):
        validate_bounded_forest(model)
        cache = model._bounded_forest_cache
    forest = cache[1]
    logarithm = _estimate(_adapt(features, forest.columns), forest)
    with np.errstate(over="ignore", invalid="ignore"):
        projected = 120. * np.expm1(logarithm)
        reference = np.maximum(0., original + np.clip(projected - original, -180., 60.))
        lower = original - np.minimum(60., .10 * original)
        upper = original + 60. * np.clip((original - 120.) / 240., 0., 1.)
        prediction = np.clip(reference, lower, upper)
    if not np.isfinite(logarithm).all() or not np.isfinite(projected).all() or not np.isfinite(prediction).all():
        raise ValueError("B forest prediction became nonfinite")
    return prediction


# Preserve package and original standalone baseline import modes.
if __package__:
    from .native_single import wrap as _wrap_single_traversal
else:
    from native_single import wrap as _wrap_single_traversal
_estimate = _wrap_single_traversal(_estimate)
