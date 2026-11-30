"""Isolated numerical kernel; model, features, calibration and SDK stay in Python."""
import ctypes
from pathlib import Path

import numpy as np
from . import residual as base


def _arg(dtype, ndim):
    return np.ctypeslib.ndpointer(dtype=dtype, ndim=ndim, flags=("C_CONTIGUOUS", "ALIGNED"))


_dll = ctypes.CDLL(str(Path(__file__).with_name("forest.so")))
_score = _dll.score_forest
_double = _arg(np.float64, 1)
_indices = _arg(np.intp, 1)
_size = ctypes.c_size_t
_score.argtypes = [_arg(np.float64, 2), _size, _size, _indices, _size, _indices, _double,
                   _indices, _indices, _double, _size, _size, ctypes.c_double, _double]
_score.restype = ctypes.c_int


def adjustment(model, x):
    features = base._matrix(x, len(model.meta["paths"]))
    if base._KEY not in model.meta:
        return np.zeros(len(features), dtype=np.float64)
    payload = model.meta[base._KEY]
    cached = getattr(model, "_bounded_residual_cache", None)
    if cached is None or cached[0] is not payload:
        base.validate_bounded_residual(model)
        cached = model._bounded_residual_cache
    forest = cached[1]
    output = np.empty(len(features), dtype=np.float64)
    for index in range(0, len(output), base._BLOCK_ROWS):
        block = features[index:index + base._BLOCK_ROWS]
        block = np.ascontiguousarray(base._transform(block, forest.setting, forest.sensors,
                                     forest.global_median, forest.mode_medians))
        scores = output[index:index + len(block)]
        code = _score(block, len(block), block.shape[1], forest.roots, len(forest.roots),
                      forest.features, forest.thresholds, forest.left, forest.right, forest.values,
                      len(forest.values), forest.depths, forest.bias, scores)
        if code:
            raise ValueError("Invalid compiled residual forest: " + str(code))
    return np.clip(output, -base._DOWN, base._UP, out=output)
