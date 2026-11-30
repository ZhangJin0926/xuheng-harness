"""Stateless single-row inference for the frozen, untapered C checkpoint schema."""

import json
from math import isfinite, tanh
from operator import mul
from pathlib import Path

if __package__:
    from .small_npz import read_checkpoint
else:
    from small_npz import read_checkpoint


_PATHS = [
    f'[["key","{group}"],["index",{index}]]'
    for group, size in (("sensors", 21), ("settings", 3))
    for index in range(size)
]
_META = {
    "batch_size", "classes", "device", "epochs", "format", "hidden", "learning_rate",
    "parameter_count", "paths", "profile", "seed", "steps", "target_mean", "target_scale", "task",
}
_RESIDUAL = "bounded_residual"
_SETTING = 21
_SENSORS = tuple(i for i in range(24) if i != _SETTING)


class UnsupportedModel(ValueError):
    """A valid base C checkpoint has a prediction extension this module cannot evaluate."""


def _number(value, maximum=float("inf")):
    if type(value) not in (int, float):
        raise ValueError("C inputs and checkpoint values must be numeric")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError("C inputs and checkpoint values must be finite") from error
    if not isfinite(number) or abs(number) > maximum:
        raise ValueError("C inputs and checkpoint values must be finite and within bounds")
    return number


def _median(row):
    if type(row) is not list or len(row) != len(_SENSORS):
        raise ValueError("Invalid C operating median")
    return tuple(map(_number, row))


def _tree(nodes):
    if type(nodes) is not list or not 1 <= len(nodes) <= 61:
        raise ValueError("Invalid C residual tree size")
    depth = [-1] * len(nodes)
    depth[0] = 0
    tree = []
    for index, node in enumerate(nodes):
        if type(node) is not list or len(node) != 5 or depth[index] < 0:
            raise ValueError("Invalid or unreachable C residual node")
        feature, threshold, left, right, value = node
        if any(type(i) is not int for i in (feature, left, right)):
            raise ValueError("Invalid C residual node indices")
        threshold, value = _number(threshold), _number(value, 1e9)
        if feature == -1:
            if left or right or threshold:
                raise ValueError("Invalid C residual leaf")
        else:
            if not (
                0 <= feature < 47 and index < left < len(nodes) and index < right < len(nodes)
                and left != right and depth[left] == depth[right] == -1 and value == 0
            ):
                raise ValueError("Invalid or shared C residual branch")
            depth[left] = depth[right] = depth[index] + 1
        tree.append((feature, threshold, left, right, value))
    return tuple(tree), max(depth)


class _NativeForest:
    """Use the existing validated forest kernel with standard-library pointers."""

    def __init__(self, library, trees, max_depth):
        import ctypes

        self._library = ctypes.CDLL(str(library))
        self._score = self._library.score_forest
        index, size, double = ctypes.c_ssize_t, ctypes.c_size_t, ctypes.c_double
        index_pointer, double_pointer = ctypes.POINTER(index), ctypes.POINTER(double)
        self._score.argtypes = [
            double_pointer, size, size, index_pointer, size, index_pointer, double_pointer,
            index_pointer, index_pointer, double_pointer, size, size, double, double_pointer,
        ]
        self._score.restype = ctypes.c_int
        roots, features, thresholds, left, right, values = [], [], [], [], [], []
        for tree in trees:
            off = len(features)
            roots.append(off)
            for position, (feature, threshold, lhs, rhs, value) in enumerate(tree):
                features.append(max(0, feature))
                thresholds.append(threshold)
                left.append(off + (position if feature == -1 else lhs))
                right.append(off + (position if feature == -1 else rhs))
                values.append(value)
        self._roots = (index * len(roots))(*roots)
        self._features = (index * len(features))(*features)
        self._thresholds = (double * len(thresholds))(*thresholds)
        self._left = (index * len(left))(*left)
        self._right = (index * len(right))(*right)
        self._values = (double * len(values))(*values)
        self._max_depth = max_depth
        self._row = double * 47
        self._output = double * 1

    def score(self, features, bias):
        output = self._output()
        status = self._score(
            self._row(*features), 1, len(features), self._roots, len(self._roots), self._features,
            self._thresholds, self._left, self._right, self._values, len(self._values),
            self._max_depth, bias, output,
        )
        if status:
            raise ValueError(f"Invalid compiled C forest: {status}")
        return output[0]


class _Forest:
    def __init__(self, payload, library):
        required = {"format", "setting", "global_median", "mode_medians", "bias", "trees"}
        if (type(payload) is not dict or set(payload) != required
                or payload["format"] != "contest.c-bounded-residual.v1"
                or type(payload["setting"]) is not int or payload["setting"] != _SETTING):
            raise ValueError("Unsupported C residual metadata")
        self.bias = _number(payload["bias"], 1e9)
        self.global_median = _median(payload["global_median"])
        self.mode_medians = {}
        modes = payload["mode_medians"]
        if type(modes) is not list or len(modes) > 4096:
            raise ValueError("Invalid C operating mode list")
        for item in modes:
            if type(item) is not list or len(item) != 2:
                raise ValueError("Invalid C operating mode")
            mode = _number(item[0])
            if mode != round(mode) or mode in self.mode_medians:
                raise ValueError("Invalid or duplicate C operating mode")
            self.mode_medians[mode] = _median(item[1])
        if type(payload["trees"]) is not list or len(payload["trees"]) != 220:
            raise ValueError("Invalid C residual tree count")
        trees, depths = zip(*map(_tree, payload["trees"]), strict=True)
        self.trees = trees
        self.native = _NativeForest(library, trees, max(depths)) if library is not None else None

    def adjust(self, row):
        offset = self.mode_medians.get(round(row[_SETTING]), self.global_median)
        features = row + tuple(row[i] - center for i, center in zip(_SENSORS, offset, strict=True))
        if not all(map(isfinite, features)):
            raise ValueError("Operating normalization produced nonfinite features")
        if self.native is not None:
            value = self.native.score(features, self.bias)
        else:
            value = self.bias
            for tree in self.trees:
                node = tree[0]
                while node[0] != -1:
                    feature, threshold, left, right, _ = node
                    node = tree[left if features[feature] <= threshold else right]
                value += node[4]
        return max(-60.0, min(12.0, value))


class Predictor:
    def __init__(self, modelpath, *, forest_library=None):
        text, arrays = read_checkpoint(modelpath)
        meta = json.loads(text)
        if (type(meta) is not dict or not _META.issubset(meta)
                or meta["format"] != "contest.cpu-mlp.v1" or meta["device"] != "cpu"
                or meta["task"] != "regression" or meta["profile"] != "C"
                or meta["classes"] != [] or meta["hidden"] != 32
                or meta["parameter_count"] != 833 or meta["paths"] != _PATHS):
            raise ValueError("Unsupported C checkpoint; expected the frozen untapered schema")
        for name in ("seed", "epochs", "steps", "hidden", "batch_size", "parameter_count"):
            if type(meta[name]) is not int or meta[name] < 0:
                raise ValueError("Invalid C checkpoint integer state")
        self.target_mean = _number(meta["target_mean"])
        self.target_scale = _number(meta["target_scale"])
        self.mean, self.scale = arrays["mean"], arrays["scale"]
        if (not 0 < _number(meta["learning_rate"]) <= 1 or not self.target_scale > 0
                or not 0 <= meta["seed"] < 2**32 or not 1 <= meta["batch_size"] <= 65536
                or any(value <= 0 for value in self.scale)):
            raise ValueError("Invalid C checkpoint scaling or training state")
        if set(meta) - _META - {_RESIDUAL}:
            if _RESIDUAL in meta:
                _Forest(meta[_RESIDUAL], None)
            raise UnsupportedModel("Unknown C prediction extension")
        self.hidden_weights = tuple(arrays["w1"][index::32] for index in range(32))
        self.hidden_bias = arrays["b1"]
        self.final_weights, self.final_bias = arrays["w2"], arrays["b2"][0]
        if forest_library is None:
            adjacent = Path(__file__).with_name("forest.so")
            forest_library = adjacent if adjacent.is_file() else None
        self.forest = _Forest(meta[_RESIDUAL], forest_library) if _RESIDUAL in meta else None

    def predict(self, inputs):
        if type(inputs) is not dict or set(inputs) != {"sensors", "settings"}:
            raise ValueError("C input must contain only sensors and settings")
        sensors, settings = inputs["sensors"], inputs["settings"]
        if type(sensors) is not list or len(sensors) != 21 or type(settings) is not list or len(settings) != 3:
            raise ValueError("C input requires 21 sensors and 3 settings")
        row = tuple(map(_number, sensors + settings))
        normalized = tuple(max(-10.0, min(10.0, (value - mean) / scale))
                           for value, mean, scale in zip(row, self.mean, self.scale, strict=True))
        hidden = (
            tanh(sum(map(mul, weights, normalized)) + bias)
            for weights, bias in zip(self.hidden_weights, self.hidden_bias, strict=True)
        )
        value = (sum(map(mul, hidden, self.final_weights)) + self.final_bias) * self.target_scale + self.target_mean
        if not isfinite(value):
            raise ValueError("C prediction is nonfinite")
        stem = max(0.0, value)
        return max(0.0, stem + self.forest.adjust(row)) if self.forest is not None else stem
