"""Prospectively frozen G hypothesis: no smearing, no MLP/Adam/scaler update."""
import json
import math
import numpy as np

KEY="b_geometric_location"
PARAMS={"rul_offset":120.,"location_ridge_alpha":10.,"feature_clip":10.,"mu_numeric_upper":math.log1p(1e6/120.)}
BANDS = ("band1_energy_0_2k", "band2_energy_2k_6k", "band3_energy_6k_12k")
AMPLITUDE = ("peak", "peak_to_peak", "mean_abs")
SHAPE = ("crest_factor", "impulse_factor", "kurtosis", "margin_factor", "shape_factor", "skewness", "spectral_kurtosis")


def columns(paths):
    result = {"horizontal": {}, "vertical": {}}
    for index, value in enumerate(paths):
        item = __import__("json").loads(value)
        if len(item) != 3 or item[0] != ["key", "features"] or item[1][0] != "key" or item[2][0] != "key":
            raise ValueError("Unexpected pointwise input paths")
        result[item[1][1]][item[2][1]] = index
    if len(paths) != 34 or any(len(v) != 17 for v in result.values()):
        raise ValueError("Expected both 17-feature vibration channels")
    return list(result.values())


def log_ratio(first, second):
    a, b = np.maximum(first, 0.), np.maximum(second, 0.)
    total = a+b
    p = np.divide(a, total, out=np.full_like(a, .5), where=total > 0)
    return np.log(p+1e-6)-np.log(1-p+1e-6)


def physical_shape(x, mappings):
    # Exact old 30D physical transform; the scientific change is the mean correction.
    features = []
    for mapping in mappings:
        bands = np.maximum(x[:, [mapping[k] for k in BANDS]], 0.)
        total = bands.sum(axis=1, keepdims=True)
        energy = np.divide(bands, total, out=np.full_like(bands, 1/3), where=total > 0)
        logs = np.log(energy+1e-6)
        composition = logs-logs.mean(axis=1, keepdims=True)
        amplitude = [log_ratio(x[:, mapping[k]], x[:, mapping["rms"]]) for k in AMPLITUDE]
        frequency = [log_ratio(x[:, mapping[k]], x[:, mapping["spectral_centroid"]]) for k in ("dominant_freq", "spectral_rms")]
        features.append(np.column_stack((composition, *amplitude, *frequency, x[:, [mapping[k] for k in SHAPE]])))
    h, v = features
    result = np.column_stack((.5*(h+v), h-v))
    if result.shape[1] != 30 or not np.isfinite(result).all():
        raise ValueError("Nonfinite physical features")
    return result


def design(x, parent, paths):
    raw = np.asarray(x, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 34 or not np.isfinite(raw).all() or np.any(parent < 0):
        raise ValueError("Invalid legal current input")
    mapping = columns(paths)
    rms = np.log1p(np.maximum(raw[:, [m["rms"] for m in mapping]], 0.).mean(axis=1))
    result = np.column_stack((rms, physical_shape(raw, mapping), np.log1p(parent/120.)))
    assert result.shape == (len(raw), 32) and np.isfinite(result).all()
    return result, rms


def fit_scale(x):
    q25, median, q75 = np.quantile(x, [.25, .5, .75], axis=0)
    scale = np.where(q75-q25 > 1e-12, q75-q25, x.std(axis=0))
    scale = np.where(scale > 1e-12, scale, 1.)
    return {"median": median.tolist(), "scale": scale.tolist()}


def standardized(spec, x):
    return np.clip((x-np.asarray(spec["median"]))/np.asarray(spec["scale"]), -10., 10.)


def fit_location(z, y):
    spec = fit_scale(z)
    a = np.column_stack((np.ones(len(z)), standardized(spec, z)))
    target = np.log1p(y/120.)
    penalty = np.eye(a.shape[1])*10.
    penalty[0, 0] = 0.
    coefficient = np.linalg.solve(a.T@a+penalty, a.T@target)
    assert np.isfinite(coefficient).all()
    return {**spec, "coefficient": coefficient.tolist()}


def location(spec, z):
    a = np.column_stack((np.ones(len(z)), standardized(spec, z)))
    return np.clip(a@np.asarray(spec["coefficient"]), 0., PARAMS["mu_numeric_upper"])


def validate(payload):
    if type(payload) is not dict or set(payload)!={"schema","parameters","location"} or payload["schema"]!="b-geometric-location.v1" or payload["parameters"]!=PARAMS:
        raise ValueError("Invalid frozen geometric head schema")
    spec=payload["location"]
    if set(spec)!={"median","scale","coefficient"} or np.asarray(spec["median"]).shape!=(32,) or np.asarray(spec["scale"]).shape!=(32,) or np.asarray(spec["coefficient"]).shape!=(33,):
        raise ValueError("Invalid compact geometric head dimensions")
    if not all(np.isfinite(spec[k]).all() for k in spec) or np.any(np.asarray(spec["scale"])<=0):
        raise ValueError("Invalid finite head parameters")

def predict(model,x):
    payload=model.meta[KEY];validate(payload)
    parent=model.predict(x)
    return predict_from_base(payload, x, parent, model.meta["paths"])


def predict_from_base(payload, x, parent, paths):
    z,_=design(x,parent,paths)
    mu=location(payload["location"],z)
    result=np.maximum(0.,120.*(np.exp(mu)-1.))
    if not np.isfinite(result).all():raise ValueError("Nonfinite geometric prediction")
    return result
