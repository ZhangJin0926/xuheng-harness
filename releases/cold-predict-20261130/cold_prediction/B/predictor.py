"""Standard-library pointwise B inference for the original MLP or B1 geometry a1."""

import argparse
import json
import math
import sys

try:
    from .small_npz import PARAMETERS, json_value, load_checkpoint, strict_number
except ImportError:
    from small_npz import PARAMETERS, json_value, load_checkpoint, strict_number


BANDS = ("band1_energy_0_2k", "band2_energy_2k_6k", "band3_energy_6k_12k")
AMPLITUDE = ("peak", "peak_to_peak", "mean_abs")
SHAPE = ("crest_factor", "impulse_factor", "kurtosis", "margin_factor",
         "shape_factor", "skewness", "spectral_kurtosis")
FREQUENCY = ("dominant_freq", "spectral_rms")
FEATURES = tuple(sorted((*BANDS, *AMPLITUDE, *SHAPE, *FREQUENCY, "rms", "spectral_centroid")))
CHANNELS = ("horizontal", "vertical")
PATHS = [[["key", "features"], ["key", channel], ["key", feature]]
         for channel in CHANNELS for feature in FEATURES]
GEOMETRIC_KEY = "b_geometric_agreement"
UPPER_MU = math.log1p(1e6 / 120.)
GEOMETRY_PARAMETERS = {
    "rul_offset": 120.0, "location_ridge_alpha": 10.0, "feature_clip": 10.0, "mu_numeric_upper": UPPER_MU,
}


class UnsupportedModel(ValueError):
    """This prototype cannot reproduce this checkpoint's prediction branch."""


def vector(value, length):
    if type(value) is not list or len(value) != length or not all(map(strict_number, value)):
        raise ValueError("invalid finite geometric vector")
    return tuple(map(float, value))


def clip(value, lower, upper):
    return min(max(value, lower), upper)


def log_ratio(first, second):
    a, b = max(first, 0.0), max(second, 0.0)
    total = a + b
    p = a / total if total > 0.0 else .5
    return math.log(p + 1e-6) - math.log(1.0 - p + 1e-6)


def channel_features(v):
    bands = [max(v[k], 0.0) for k in BANDS]
    total = sum(bands)
    weights = [band/total for band in bands] if total > 0.0 else [1/3] * 3
    logs = [math.log(share + 1e-6) for share in weights]
    mean_log = sum(logs) / 3.0
    return [
        *(log - mean_log for log in logs),
        *(log_ratio(v[k], v["rms"]) for k in AMPLITUDE),
        *(log_ratio(v[k], v["spectral_centroid"]) for k in FREQUENCY),
        *(v[k] for k in SHAPE),
    ]


def geometric_design(horizontal, vertical, parent):
    h, v = channel_features(horizontal), channel_features(vertical)
    rms = math.log1p(.5 * (max(horizontal["rms"], 0.0) + max(vertical["rms"], 0.0)))
    z = [
        rms,
        *(.5 * (first + second) for first, second in zip(h, v)),
        *(first - second for first, second in zip(h, v)),
        math.log1p(parent / 120.0),
    ]
    if not all(map(math.isfinite, z)):
        raise ValueError("nonfinite B physical features")
    return z


def matrix_columns(flat, hidden):
    return tuple(tuple(flat[col::hidden]) for col in range(hidden))


class Predictor:
    def __init__(self, model_path):
        meta, arrays = load_checkpoint(model_path)
        if (meta.get("format"), meta.get("device"), meta.get("task")) != ("contest.cpu-mlp.v1", "cpu", "regression"):
            raise ValueError("expected a CPU B regression checkpoint")
        if meta.get("profile") != "B" or meta.get("target_unit") != "minutes" or meta.get("classes") != []:
            raise ValueError("expected B inputs and a regression output")
        if (type(meta.get("paths")) is not list or len(meta["paths"]) != len(PATHS)
                or any(type(p) is not str for p in meta["paths"]) or [json.loads(p) for p in meta["paths"]] != PATHS):
            raise ValueError("expected the exact two current 17-feature channels")
        state = ("seed", "epochs", "steps", "hidden", "batch_size", "parameter_count")
        if any(type(meta.get(k)) is not int or meta[k] < 0 for k in state):
            raise ValueError("invalid checkpoint integer state")
        if not 0 <= meta["seed"] < 2**32 or not 1 <= meta["batch_size"] <= 65536:
            raise ValueError("invalid checkpoint counter or batch definition")
        if any(not strict_number(meta.get(k)) for k in ("target_mean", "target_scale", "learning_rate")):
            raise ValueError("nonfinite B target scaling or learning rate")
        if meta["target_scale"] <= 0.0 or not 0.0 < meta["learning_rate"] <= 1.0:
            raise ValueError("invalid B target scaling or learning rate")
        self.mean, self.scale = tuple(arrays["mean"]), tuple(arrays["scale"])
        self.target_mean, self.target_scale = meta["target_mean"], meta["target_scale"]
        hidden = meta["hidden"]
        if meta["parameter_count"] != sum(len(arrays[name]) for name in PARAMETERS):
            raise ValueError("reference B parameter count mismatch")
        if "bounded_forest" in meta:
            forest = meta["bounded_forest"]
            if type(forest) is not dict or forest.get("format") != "contest.b-r08-r39.v1":
                raise ValueError("unknown or invalid B forest format")
            raise UnsupportedModel("known B forest must be loaded and validated by the original predictor")
        self.stock = matrix_columns(arrays["w1"], hidden), arrays["b1"], arrays["w2"], arrays["b2"][0]
        self.pair = None
        if GEOMETRIC_KEY in meta:
            if meta.get("profile") != "B":
                raise ValueError("geometric B checkpoint must carry its B profile")
            self.pair = self._read_pair(meta[GEOMETRIC_KEY], hidden)
        self.branch = "geometric_a1" if self.pair else "bare_mlp"

    @staticmethod
    def _read_pair(payload, width):
        if (type(payload) is not dict or set(payload) != {"contract", "source_fit", "raw_parent"}
                or payload["contract"] != "b_geometric_equal_bearing_a1"):
            raise ValueError("unknown B geometric agreement contract")
        fit = payload["source_fit"]
        if (type(fit) is not dict or set(fit) != {"schema", "parameters", "location"}
                or fit["schema"] != "b-geometric-location.v1" or fit["parameters"] != GEOMETRY_PARAMETERS):
            raise ValueError("invalid B geometric fit")
        location = fit["location"]
        if type(location) is not dict or set(location) != {"median", "scale", "coefficient"}:
            raise ValueError("unknown B location payload")
        median = vector(location["median"], 32)
        scale = vector(location["scale"], 32)
        coefficient = vector(location["coefficient"], 33)
        if any(x <= 0.0 for x in scale):
            raise ValueError("invalid B location scale")
        raw = payload["raw_parent"]
        if type(raw) is not dict or set(raw) != set(PARAMETERS):
            raise ValueError("invalid B geometry parent payload")
        if (type(raw["w1"]) is not list or len(raw["w1"]) != 34
                or type(raw["w2"]) is not list or len(raw["w2"]) != width):
            raise ValueError("invalid B embedded parent weight matrix")
        xw = tuple(vector(row, width) for row in raw["w1"])
        yw = tuple(vector(row, 1)[0] for row in raw["w2"])
        raw_mlp = tuple(zip(*xw)), vector(raw["b1"], width), yw, vector(raw["b2"], 1)[0]
        return raw_mlp, median, scale, coefficient

    def _mlp(self, values, weights):
        w1, b1, w2, b2 = weights
        hidden = [math.tanh(math.sumprod(values, node) + bias) for node, bias in zip(w1, b1)]
        output = (math.sumprod(hidden, w2) + b2) * self.target_scale + self.target_mean
        if not math.isfinite(output):
            raise ValueError("nonfinite B regression prediction")
        return max(0.0, output)

    def components(self, inputs):
        if type(inputs) is not dict or set(inputs) != {"features"}:
            raise ValueError("B prediction expects only the current features")
        channels = inputs["features"]
        if type(channels) is not dict or set(channels) != set(CHANNELS):
            raise ValueError("B prediction expects horizontal and vertical channels")
        raw = []
        for channel in CHANNELS:
            one = channels[channel]
            if type(one) is not dict or set(one) != set(FEATURES):
                raise ValueError("B feature keys differ from the checkpoint schema")
            if not all(map(strict_number, one.values())):
                raise ValueError("B features must be finite numeric values")
            raw.extend(float(one[key]) for key in FEATURES)
        normalized = [clip((x - m) / s, -10.0, 10.0)
                      for x, m, s in zip(raw, self.mean, self.scale, strict=True)]
        stock = self._mlp(normalized, self.stock)
        if not self.pair:
            return stock, None, False
        raw_parent, median, scale, coef = self.pair
        parent = self._mlp(normalized, raw_parent)
        z = geometric_design(channels["horizontal"], channels["vertical"], parent)
        transformed = [clip((x - m) / s, -10.0, 10.0)
                       for x, m, s in zip(z, median, scale, strict=True)]
        mu = clip(math.sumprod([1.0, *transformed], coef), 0.0, UPPER_MU)
        geometry = max(0.0, 120.0 * (math.exp(mu) - 1.0))
        if not math.isfinite(geometry):
            raise ValueError("nonfinite geometric B prediction")
        return stock, geometry, abs(geometry - stock) <= max(stock, 120.0)

    def predict(self, inputs):
        stock, geometry, choose_geometry = self.components(inputs)
        return geometry if choose_geometry else stock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    model = Predictor(args.checkpoint)
    for line in sys.stdin:
        if not line.strip():
            continue
        row = json_value(line)
        if type(row) is not dict or "inputs" not in row or set(row) - {"task", "inputs"}:
            raise ValueError("prediction request requires only task and inputs")
        if row.get("task", "regression") != "regression":
            raise ValueError("prediction task mismatch")
        print(json.dumps({"outputs": {"value": model.predict(row["inputs"])}}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
