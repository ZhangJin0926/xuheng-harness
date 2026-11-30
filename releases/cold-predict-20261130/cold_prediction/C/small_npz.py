"""Read the bounded, non-pickle NPY subset used by the C inference checkpoint."""

from ast import literal_eval
from math import isfinite, prod
from pathlib import Path
from struct import Struct, unpack
from zipfile import ZipFile


MAX_BYTES = 16 * 1024 * 1024
_HEAD = Struct("<6s2sH")
_SHAPES = {"w1": (24, 32), "b1": (32,), "w2": (32, 1), "b2": (1,)}
_TENSORS = {
    **_SHAPES,
    **{prefix + name: shape
       for prefix in ("adam_first_", "adam_second_") for name, shape in _SHAPES.items()},
    "mean": (24,),
    "scale": (24,),
}


def _read_member(archive, name, shape):
    with archive.open(name + ".npy") as stream:
        prefix = stream.read(_HEAD.size)
        if len(prefix) != _HEAD.size:
            raise ValueError("Incomplete C tensor header")
        magic, version, header_length = _HEAD.unpack(prefix)
        if magic != b"\x93NUMPY" or version != b"\x01\x00" or not 1 <= header_length <= 4096:
            raise ValueError("Unsupported C tensor format")
        try:
            header = literal_eval(stream.read(header_length).decode("ascii").strip())
        except (ValueError, SyntaxError, RecursionError) as error:
            raise ValueError("Invalid C tensor header") from error
        if (type(header) is not dict or set(header) != {"descr", "fortran_order", "shape"}
                or header["shape"] != shape or header["fortran_order"] is not False):
            raise ValueError("Invalid C tensor shape or ordering")
        dtype = header["descr"]
        if name == "metadata":
            if not isinstance(dtype, str) or not dtype.startswith("<U") or not dtype[2:].isdecimal():
                raise ValueError("Unsupported C metadata encoding")
            length = int(dtype[2:]) * 4
        else:
            if dtype != "<f8":
                raise ValueError("C tensors must contain little-endian float64 values")
            length = prod(shape) * 8
        if not 1 <= length <= MAX_BYTES:
            raise ValueError("Invalid C tensor length")
        raw = stream.read(length + 1)
        if len(raw) != length:
            raise ValueError("C tensor payload length disagrees with the header")
    if name == "metadata":
        return raw.decode("utf-32-le")
    values = unpack(f"<{prod(shape)}d", raw)
    if not all(map(isfinite, values)) or (
        name.startswith("adam_second_") and any(value < 0 for value in values)
    ):
        raise ValueError("Invalid C tensor values")
    return values


def read_checkpoint(path):
    """Return metadata text and float64 tensors without importing or executing model code."""
    path = Path(path)
    if not 0 < path.stat().st_size <= MAX_BYTES:
        raise ValueError("C checkpoint size is outside the supported range")
    with ZipFile(path) as archive:
        members = archive.infolist()
        expected = {name + ".npy" for name in (*_TENSORS, "metadata")}
        if (len(members) != len(expected) or {item.filename for item in members} != expected
                or sum(item.file_size for item in members) > MAX_BYTES):
            raise ValueError("Unsupported C checkpoint members")
        metadata = _read_member(archive, "metadata", ())
        weights = {}
        for name, shape in _TENSORS.items():
            values = _read_member(archive, name, shape)
            if not name.startswith("adam_"):
                weights[name] = values
    return metadata, weights
