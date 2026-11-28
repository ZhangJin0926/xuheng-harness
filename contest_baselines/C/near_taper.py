"""Fixed current-prediction near-failure adjustment for bounded C checkpoints."""

import numpy as np


NEAR_TAPER_KEY = "c_near_taper"
NEAR_TAPER_VERSION = "quarter_cycle_taper_60_90_v1"
_FULL_END = 60.0
_ZERO_START = 90.0
_WIDTH = _ZERO_START - _FULL_END
_MAX_REDUCTION = 0.25


def validate_near_taper(meta):
    if NEAR_TAPER_KEY not in meta:
        return
    if (meta.get(NEAR_TAPER_KEY) != NEAR_TAPER_VERSION
            or meta.get("profile") != "C"
            or meta.get("task") != "regression"
            or "bounded_residual" not in meta):
        raise ValueError("invalid C near-failure adjustment")


def apply_near_taper(estimate):
    """Adjust the newly allocated nonnegative estimate in place."""
    if len(estimate) == 1:
        current = float(estimate[0])
        if current >= _ZERO_START:
            return estimate
        fraction = min(1.0, (_ZERO_START - current) / _WIDTH)
        shift = _MAX_REDUCTION * fraction * fraction * (3.0 - 2.0 * fraction)
        estimate[0] = max(0.0, current - shift)
        return estimate
    fraction = np.clip((_ZERO_START - estimate) / _WIDTH, 0.0, 1.0)
    shift = _MAX_REDUCTION * fraction * fraction * (3.0 - 2.0 * fraction)
    np.subtract(estimate, shift, out=estimate)
    np.maximum(estimate, 0.0, out=estimate)
    return estimate
