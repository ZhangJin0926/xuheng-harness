"""Numeric, bounded C residual correction stored in the existing checkpoint metadata."""

from dataclasses import dataclass
import json
import math

import numpy as np


_KEY = "bounded_residual"
_FORMAT = "contest.c-bounded-residual.v1"
_ROUNDS = 220
_MAX_NODES = 61
_MIN_MODE_SUPPORT = 100
_MAX_MODES = 4096
_BLOCK_ROWS = 512
_MAX_NODE_VALUE = 1e9
_DOWN = 60.
_UP = 12.
_SETTING_PATH = [["key", "settings"], ["index", 0]]


@dataclass(frozen=True, slots=True)
class _Residual:
    setting: int
    sensors: np.ndarray
    global_median: np.ndarray
    mode_medians: dict
    bias: float
    roots: np.ndarray
    depths: int
    features: np.ndarray
    thresholds: np.ndarray
    left: np.ndarray
    right: np.ndarray
    values: np.ndarray


def _operating_column(model):
    if model.meta.get("task") != "regression" or model.meta.get("profile") != "C":
        raise ValueError("Bounded residual requires a C regression checkpoint")
    try:
        matches = [index for index, path in enumerate(model.meta["paths"])
                   if json.loads(path) == _SETTING_PATH]
    except (KeyError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError("Invalid C feature paths") from exc
    if len(matches) != 1:
        raise ValueError("Expected one C operating-setting feature")
    return matches[0]


def _matrix(x, width):
    array = np.asarray(x, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] != width or not np.isfinite(array).all():
        raise ValueError("Invalid C residual feature matrix")
    return array


def _sensors(width, setting):
    return np.asarray([index for index in range(width) if index != setting], dtype=np.intp)


def _transform(x, setting, sensors, global_median, mode_medians):
    if len(x) == 1:
        row = x[0]
        offset = mode_medians.get(np.rint(row[setting]), global_median)
        with np.errstate(over="ignore", invalid="ignore"):
            transformed = np.concatenate((row, row[sensors] - offset))[None, :]
        if not np.isfinite(transformed).all():
            raise ValueError("Operating normalization produced nonfinite features")
        return transformed
    modes = np.rint(x[:, setting])
    offsets = np.broadcast_to(global_median, (len(x), len(sensors))).copy()
    for mode, median in mode_medians.items():
        offsets[modes == mode] = median
    with np.errstate(over="ignore", invalid="ignore"):
        transformed = np.column_stack((x, x[:, sensors] - offsets))
    if not np.isfinite(transformed).all():
        raise ValueError("Operating normalization produced nonfinite features")
    return transformed


def _number(value, field, maximum=math.inf):
    try:
        if type(value) in (int, float) and math.isfinite(value) and abs(value) <= maximum:
            return float(value)
    except OverflowError:
        pass
    raise ValueError(f"Invalid C residual {field}")


def _median(value, size):
    if type(value) is not list or len(value) != size:
        raise ValueError("Invalid C residual median shape")
    return np.asarray([_number(item, "median") for item in value])


def _compile(model, payload):
    if type(payload) is not dict or set(payload) != {
        "format", "setting", "global_median", "mode_medians", "bias", "trees",
    } or payload["format"] != _FORMAT:
        raise ValueError("Invalid C residual metadata format")
    width = len(model.meta["paths"])
    setting = _operating_column(model)
    if type(payload["setting"]) is not int or payload["setting"] != setting:
        raise ValueError("C residual setting does not match the checkpoint input")
    sensors = _sensors(width, setting)
    global_median = _median(payload["global_median"], len(sensors))
    mode_medians = {}
    modes = payload["mode_medians"]
    if type(modes) is not list or len(modes) > _MAX_MODES:
        raise ValueError("Invalid C residual operating modes")
    for item in modes:
        if type(item) is not list or len(item) != 2:
            raise ValueError("Invalid C residual operating mode")
        mode = _number(item[0], "operating mode")
        if mode != np.rint(mode) or mode in mode_medians:
            raise ValueError("Invalid or duplicate C residual operating mode")
        mode_medians[mode] = _median(item[1], len(sensors))
    bias = _number(payload["bias"], "bias", _MAX_NODE_VALUE)
    trees = payload["trees"]
    if type(trees) is not list or len(trees) != _ROUNDS:
        raise ValueError("Invalid C residual tree count")
    roots, features, thresholds, left, right, values = [], [], [], [], [], []
    maximum_depth = 0
    for tree in trees:
        if type(tree) is not list or not 1 <= len(tree) <= _MAX_NODES:
            raise ValueError("Invalid C residual tree size")
        start = len(features)
        roots.append(start)
        depths = [None] * len(tree)
        depths[0] = 0
        for index, node in enumerate(tree):
            if type(node) is not list or len(node) != 5 or depths[index] is None:
                raise ValueError("Invalid or unreachable C residual node")
            feature, threshold, lhs, rhs, value = node
            if any(type(part) is not int for part in (feature, lhs, rhs)):
                raise ValueError("Invalid C residual node indices")
            threshold = _number(threshold, "threshold")
            value = _number(value, "leaf value", _MAX_NODE_VALUE)
            if feature == -1:
                if lhs != 0 or rhs != 0 or threshold != 0:
                    raise ValueError("Invalid C residual leaf")
                feature, lhs, rhs = 0, index, index
            else:
                if not (0 <= feature < 2 * width - 1 and index < lhs < len(tree)
                        and index < rhs < len(tree) and lhs != rhs
                        and depths[lhs] is None and depths[rhs] is None and value == 0):
                    raise ValueError("Invalid, cyclic or shared C residual tree branch")
                depths[lhs] = depths[rhs] = depths[index] + 1
                maximum_depth = max(maximum_depth, depths[lhs])
            features.append(feature)
            thresholds.append(threshold)
            left.append(start + lhs)
            right.append(start + rhs)
            values.append(value)
    return _Residual(setting, sensors, global_median, mode_medians, bias,
                     np.asarray(roots, dtype=np.intp), maximum_depth, np.asarray(features, dtype=np.intp),
                     np.asarray(thresholds), np.asarray(left, dtype=np.intp), np.asarray(right, dtype=np.intp),
                     np.asarray(values))


def validate_bounded_residual(model):
    """Validate checkpoint metadata and refresh the per-model prediction cache."""
    if _KEY in model.meta:
        payload = model.meta[_KEY]
        model._bounded_residual_cache = (payload, _compile(model, payload))
    elif hasattr(model, "_bounded_residual_cache"):
        del model._bounded_residual_cache


def _condition_centers(features, target, setting, sensors, *, half_high_life):
    modes = np.rint(features[:, setting])
    default = np.median(features[:, sensors], axis=0)
    if half_high_life:
        high_life = target >= np.quantile(target, .75)
        default = .5 * default + .5 * np.median(features[high_life][:, sensors], axis=0)
    by_mode = {}
    for mode, count in zip(*np.unique(modes, return_counts=True)):
        if count < _MIN_MODE_SUPPORT:
            continue
        rows = modes == mode
        median = np.median(features[rows][:, sensors], axis=0)
        if half_high_life:
            high_life = rows & (target >= np.quantile(target[rows], .75))
            if np.count_nonzero(high_life) >= _MIN_MODE_SUPPORT:
                median = .5 * median + .5 * np.median(features[high_life][:, sensors], axis=0)
        by_mode[mode] = median
    return default, by_mode


def fit_bounded_residual(model, x, y, *, half_high_life=False):
    """Fit the frozen squared-error residual model using the authorized training projection."""
    if _KEY in model.meta:
        raise ValueError("Remove the inherited C residual before starting a new fit")
    setting = _operating_column(model)
    features = _matrix(x, len(model.meta["paths"]))
    target = np.asarray(y, dtype=np.float64)
    if not len(features) or target.shape != (len(features),) or not np.isfinite(target).all() or np.any(target < 0):
        raise ValueError("Invalid C residual training labels")
    sensors = _sensors(features.shape[1], setting)
    global_median, mode_medians = _condition_centers(
        features, target, setting, sensors, half_high_life=half_high_life,
    )
    if len(mode_medians) > _MAX_MODES:
        raise ValueError("C residual has too many operating modes")
    base = np.asarray(model.predict(features))
    if base.shape != target.shape or not np.isfinite(base).all() or np.any(base < 0):
        raise ValueError("Invalid uncorrected C predictions")

    import sklearn
    from sklearn.ensemble import HistGradientBoostingRegressor

    if sklearn.__version__ != "1.7.2":
        raise RuntimeError("C residual training requires scikit-learn 1.7.2")
    estimator = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=_ROUNDS, learning_rate=.06, max_leaf_nodes=31,
        min_samples_leaf=80, l2_regularization=2., early_stopping=False, random_state=42,
    )
    estimator.fit(_transform(features, setting, sensors, global_median, mode_medians), target - base)
    trees = []
    for stage in estimator._predictors:
        if len(stage) != 1:
            raise ValueError("Expected one C residual tree per iteration")
        tree = []
        for node in stage[0].nodes:
            if node["is_leaf"]:
                tree.append([-1, 0., 0, 0, float(node["value"])])
            else:
                if node["is_categorical"]:
                    raise ValueError("C residual only supports numeric tree splits")
                tree.append([int(node["feature_idx"]), float(node["num_threshold"]),
                             int(node["left"]), int(node["right"]), 0.])
        trees.append(tree)
    payload = {
        "format": _FORMAT, "setting": setting, "global_median": global_median.tolist(),
        "mode_medians": [[float(mode), median.tolist()] for mode, median in mode_medians.items()],
        "bias": float(estimator._baseline_prediction.item()), "trees": trees,
    }
    _compile(model, payload)
    return payload


def _estimate_one(features, residual):
    row = _transform(features, residual.setting, residual.sensors,
                     residual.global_median, residual.mode_medians)[0]
    positions = residual.roots
    for _ in range(residual.depths):
        smaller = row[residual.features[positions]] <= residual.thresholds[positions]
        positions = np.where(smaller, residual.left[positions], residual.right[positions])
    terms = np.empty(len(residual.roots) + 1, dtype=np.float64)
    terms[0] = residual.bias
    terms[1:] = residual.values[positions]
    return np.cumsum(terms)[-1:]


def residual_adjustment(model, x):
    """Apply only the residual correction. The caller clamps the final RUL to zero."""
    features = _matrix(x, len(model.meta["paths"]))
    if _KEY not in model.meta:
        return np.zeros(len(features), dtype=np.float64)
    payload = model.meta[_KEY]
    cache = getattr(model, "_bounded_residual_cache", None)
    if cache is None or cache[0] is not payload:
        validate_bounded_residual(model)
        cache = model._bounded_residual_cache
    residual = cache[1]
    if len(features) == 1:
        return np.clip(_estimate_one(features, residual), -_DOWN, _UP)
    estimates = np.empty(len(features), dtype=np.float64)
    for start in range(0, len(features), _BLOCK_ROWS):
        block = _transform(features[start:start + _BLOCK_ROWS], residual.setting, residual.sensors,
                           residual.global_median, residual.mode_medians)
        positions = np.broadcast_to(residual.roots, (len(block), len(residual.roots)))
        rows = np.arange(len(block))[:, None]
        for _ in range(residual.depths):
            smaller = block[rows, residual.features[positions]] <= residual.thresholds[positions]
            positions = np.where(smaller, residual.left[positions], residual.right[positions])
        terms = np.empty((len(block), len(residual.roots) + 1), dtype=np.float64)
        terms[:, 0] = residual.bias
        terms[:, 1:] = residual.values[positions]
        # Match scikit-learn's sequential order of adding each tree to the bias.
        np.add.accumulate(terms, axis=1, out=terms)
        estimates[start:start + len(block)] = terms[:, -1]
    return np.clip(estimates, -_DOWN, _UP)
