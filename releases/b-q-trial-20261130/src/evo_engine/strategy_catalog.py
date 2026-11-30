"""Retrieve a task-specific review checklist from the bundled text catalog."""

import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _catalog():
    return json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))


def review_hint(dataset, risk_passes):
    hint = _catalog()[dataset]["hint"]
    if not risk_passes:
        return f"{hint} Safety check failed; keep the parent."
    return hint
