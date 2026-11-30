"""Use a validated feature schema while preserving the generic reader."""

from functools import lru_cache
import json
import math


_VECTOR_FIELDS = {"features", "sensors", "settings"}


def _encode_path(path):
    return json.dumps(path, ensure_ascii=False, separators=(",", ":"))


@lru_cache(maxsize=8)
def _compile_paths(expected):
    known = {}
    for encoded in expected:
        try:
            path = tuple(tuple(step) for step in json.loads(encoded))
            valid = all(len(step) == 2 and (
                (step[0] == "key" and type(step[1]) is str) or
                (step[0] == "index" and type(step[1]) is int and step[1] >= 0)
            ) for step in path)
            if valid and _encode_path(path) == encoded:
                known[path] = encoded
        except (TypeError, ValueError):
            continue
    lengths = {}
    for path in known:
        if len(path) != 2 or len(path[0]) != 2 or len(path[1]) != 2:
            break
        kind, key = path[0]
        index_kind, index = path[1]
        if kind != "key" or key not in _VECTOR_FIELDS or index_kind != "index" or type(index) is not int:
            break
        if index != lengths.get(key, 0):
            break
        lengths[key] = index + 1
    else:
        vectors = tuple(sorted(lengths.items()))
        canonical = tuple(_encode_path((("key", key), ("index", index)))
                          for key, length in vectors for index in range(length))
        if expected and len(expected) <= 4096 and canonical == expected:
            return known, vectors
    return known, ()


def _vector_values(inputs, vectors):
    if not vectors or type(inputs) is not dict or len(inputs) != len(vectors):
        return None
    values = []
    for key, length in vectors:
        array = inputs.get(key)
        if type(array) is not list or len(array) != length:
            return None
        if not all(type(value) in (float, int) and math.isfinite(value) for value in array):
            return None
        values.extend(array)
    return values


def feature_flattener(expected, flatten):
    known, vectors = _compile_paths(tuple(expected))

    def encode(path):
        return known.get(path) or _encode_path(path)

    def read(inputs):
        values = _vector_values(inputs, vectors)
        if values is not None:
            return expected, values
        return flatten(inputs, encode_path=encode)

    return read
