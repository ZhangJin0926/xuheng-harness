"""Train-only geometric expert with a fixed, current-output agreement bound."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np

try:
    from . import geometry
except ImportError:
    import geometry

KEY = "b_geometric_agreement"
CONTRACT = "b_geometric_equal_bearing_a1"
RISK_LIMIT = 120.0
MIN_SOURCE = 64
MIN_HALF = 20
MIN_GROUP = 5
EPS = 1e-9
_RAW_KEYS = ("w1", "b1", "w2", "b2")
UPPER_MENU = (.1, .25, .5, 1.)


def canonical(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _snapshot(model):
    return {name: model.params[name].tolist() for name in _RAW_KEYS}


def validate(model):
    payload = model.meta[KEY]
    if (type(payload) is not dict or set(payload) not in (
            {"contract", "source_fit", "raw_parent"}, {"contract", "source_fit", "raw_parent", "upper_agreement"})
            or payload["contract"] != CONTRACT or model.meta.get("profile") != "B"):
        raise ValueError("Invalid B geometric agreement checkpoint")
    q = payload.get("upper_agreement", 1.)
    if type(q) is not float or q not in UPPER_MENU:
        raise ValueError("Unknown B upper agreement")
    geometry.validate(payload["source_fit"])
    if type(payload["raw_parent"]) is not dict or set(payload["raw_parent"]) != set(_RAW_KEYS):
        raise ValueError("Invalid B geometric parent shape")
    raw = tuple(np.asarray(payload["raw_parent"][name], dtype=np.float64) for name in _RAW_KEYS)
    for name, a in zip(_RAW_KEYS, raw, strict=True):
        if a.shape != model.params[name].shape or not np.isfinite(a).all():
            raise ValueError("Invalid B geometric parent tensor")
    return payload, raw


def _raw_predict(model, x, raw):
    w1, b1, w2, b2 = raw
    z = np.tanh(model.normalized(x) @ w1 + b1)
    return np.maximum(0., (z @ w2 + b2)[:, 0] * model.meta["target_scale"] + model.meta["target_mean"])


def predict_pair(model, x, stock):
    payload, raw = model._geometric_pair
    parent = _raw_predict(model, x, raw)
    geometry_prediction = geometry.predict_from_base(payload["source_fit"], x, parent, model.meta["paths"])
    return _route(stock, geometry_prediction, payload.get("upper_agreement", 1.))


def _route(stock, g, q):
    delta, bound = g - stock, np.maximum(stock, 120.)
    choose = (delta >= -bound) & (delta <= q * bound)
    return np.where(choose, g, stock)


def _validation_groups(path, ids):
    entries = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(entries) != len(ids) or any(row.get("id") != item for row, item in zip(entries, ids)):
        return None
    groups = [row["meta"].get("bearing") if isinstance(row.get("meta"), dict) else None for row in entries]
    if any(not isinstance(group, str) or not group or len(group) > 100 for group in groups):
        return None
    return np.asarray(groups)


def _rmse(truth, p):
    return float(np.sqrt(np.mean((truth - p) ** 2)))


def _near(y, p):
    mask = y <= RISK_LIMIT
    if not mask.any():
        return {"support": 0}
    err = p[mask] - y[mask]
    return {"support": int(mask.sum()), "rmse": _rmse(y[mask], p[mask]),
            "overestimate_P90": float(np.quantile(np.maximum(err, 0), .9)),
            "underestimate_P90": float(np.quantile(np.maximum(-err, 0), .9))}


def _compare(y, stock, g_pair, roots, mask):
    notes = []
    supported = True
    for root in sorted(set(roots)):
        present = mask & (roots == root)
        count = int(present.sum())
        if count < MIN_GROUP:
            supported = False
            notes.append({"bearing": root, "support": count})
            continue
        p, g = _rmse(y[present], stock[present]), _rmse(y[present], g_pair[present])
        relative = 1. - g / p if p > EPS else None
        supported = supported and relative is not None
        notes.append({"bearing": root, "support": count, "stock_RMSE": p, "candidate_RMSE": g,
                      "signed_normalized_improvement": relative})
    values = [note.get("signed_normalized_improvement") for note in notes]
    ready = supported and len(notes) >= 2 and int(mask.sum()) >= MIN_HALF and None not in values
    return {"support": int(mask.sum()), "supported": bool(ready), "by_bearing": notes,
            "signed_equal_bearing_improvement": float(np.mean(values)) if ready else None,
            "stock_RMSE": _rmse(y[mask], stock[mask]) if mask.any() else None,
            "candidate_RMSE": _rmse(y[mask], g_pair[mask]) if mask.any() else None}


def consider(train_path, validation_path, parent_path, stock_checkpoint, geometric_checkpoint):
    """Fit from the actual parent's raw MLP and verify saved forecasts before considering it."""
    from .bounded_forest import KEY as FOREST_KEY
    from .data import read_dataset
    from .model import Model, checkpoint_digest

    start = time.monotonic()
    stock = Model.load(stock_checkpoint)
    parent = Model.load(parent_path)
    paths = parent.meta["paths"]
    train = read_dataset(train_path, "regression", expected_paths=paths)
    validation = read_dataset(validation_path, "regression", expected_paths=paths)
    report = {"contract": CONTRACT, "branch_selected": "stock", "agreement_factor": 1.0,
              "train_sha256": train["sha256"], "train_rows": len(train["y"]),
              "true_parent_checkpoint_sha256": checkpoint_digest(parent_path),
              "stock_candidate_checkpoint_sha256": checkpoint_digest(stock_checkpoint)}
    roots = _validation_groups(validation_path, validation["ids"])
    source_y, validation_y = train["y"], validation["y"]
    if len(source_y) < MIN_SOURCE or np.unique(source_y).size < 2 or np.any(source_y < 0) or roots is None:
        return {**report, "reason": "insufficient_source_or_bearing_metadata", "wall_seconds": time.monotonic() - start}
    original = parent.predict(validation["x"])
    branch = _snapshot(parent)
    cleared = [key for key in (KEY, FOREST_KEY) if parent.meta.pop(key, None) is not None]
    raw_parent = parent.predict(train["x"])
    assert np.array_equal(raw_parent, _raw_predict(
        parent, train["x"], tuple(parent.params[k] for k in _RAW_KEYS)))
    fitting_at = time.monotonic()
    design, _ = geometry.design(train["x"], raw_parent, paths)
    head = geometry.fit_location(design, source_y)
    fitting_seconds = time.monotonic() - fitting_at
    for name in ("mean", "scale"):
        np.testing.assert_array_equal(getattr(parent, name), getattr(stock, name))
    for key in ("target_mean", "target_scale", "paths"):
        if parent.meta[key] != stock.meta[key]:
            raise ValueError("B physical and target normalization changed during stock continuation")
    stock_value = stock.predict(validation["x"])
    src_fit = {"schema": "b-geometric-location.v1", "parameters": geometry.PARAMS.copy(), "location": head}
    raw_eval = _raw_predict(stock, validation["x"], tuple(np.asarray(branch[k]) for k in _RAW_KEYS))
    direct = geometry.predict_from_base(src_fit, validation["x"], raw_eval, paths)
    parity = np.arange(len(validation_y)) % 2 == 0
    routes = {q: _route(stock_value, direct, q) for q in UPPER_MENU}
    scores = {q: _compare(validation_y, stock_value, result, roots, parity) for q, result in routes.items()}
    usable = [q for q, result in scores.items() if result["supported"]]
    q = max(usable, key=lambda s: scores[s]["signed_equal_bearing_improvement"]) if usable else 1.
    stock.meta[KEY] = {"contract": CONTRACT, "raw_parent": branch, "source_fit": src_fit, "upper_agreement": q}
    stock.save(geometric_checkpoint)
    reloaded = Model.load(geometric_checkpoint)
    mixed = reloaded.predict(validation["x"])
    fitted_design, _ = geometry.design(validation["x"],
        _raw_predict(reloaded, validation["x"], tuple(np.asarray(branch[k]) for k in _RAW_KEYS)), paths)
    fitted_geometry = np.maximum(0., 120. * (np.exp(geometry.location(head, fitted_design)) - 1.))
    correct = _route(stock_value, fitted_geometry, q)
    np.testing.assert_array_equal(mixed, correct)
    halves = {k: _compare(validation_y, stock_value, mixed, roots, side)
              for k, side in (("even", parity), ("odd", ~parity))}
    both = all(part["supported"] and part["signed_equal_bearing_improvement"] > EPS for part in halves.values())
    parent_rmse, stock_rmse, mixed_rmse = (_rmse(validation_y, p) for p in (original, stock_value, mixed))
    winner = both and stock_rmse - mixed_rmse > EPS and parent_rmse - mixed_rmse > EPS
    report.update(branch_selected="agreement_a1" if winner else "stock",
                  reason="two_halves_and_full_primary_improve" if winner else "declined_on_current_validation",
                  guard_passes=winner, validation_halves=halves, parent_RMSE=parent_rmse, stock_RMSE=stock_rmse,
                  agreement_RMSE=mixed_rmse, branch_checkpoint_sha256=checkpoint_digest(geometric_checkpoint),
                  raw_parent_sha256=hashlib.sha256(canonical(branch)).hexdigest(), raw_parent_auxiliary_heads_cleared=cleared,
                  changed_validation_rows=int(np.sum(mixed != stock_value)),
                  near_failure={name: _near(validation_y, p) for name, p in
                                (("parent", original), ("stock", stock_value), ("agreement", mixed))},
                  source_fit_seconds=fitting_seconds, wall_seconds=time.monotonic() - start,
                  agreement_factor=q, upper_menu_calibration={
                      str(k): scores[k]["signed_equal_bearing_improvement"] for k in scores},
                  _parent_values=original, _agreement_values=mixed, _truth=validation_y)
    return report
