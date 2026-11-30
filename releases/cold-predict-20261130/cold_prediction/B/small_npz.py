"""Read bounded numeric NPY records in an existing B checkpoint, without NumPy."""

from array import array
from ast import literal_eval
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile


MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024
MAX_HEADER_BYTES = 10_000
PARAMETERS = ("w1", "b1", "w2", "b2")
ADAM_FIRST = tuple("adam_first_" + key for key in PARAMETERS)
ADAM_SECOND = tuple("adam_second_" + key for key in PARAMETERS)
MEMBERS = (*PARAMETERS, *ADAM_FIRST, *ADAM_SECOND, "mean", "scale", "metadata")


def strict_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def read_record(raw):
    if len(raw) < 12 or raw[:6] != b"\x93NUMPY":
        raise ValueError("invalid NPY magic")
    version = tuple(raw[6:8])
    if version == (1, 0):
        size_field, codec = 2, "latin1"
    elif version in {(2, 0), (3, 0)}:
        size_field, codec = 4, "latin1" if version == (2, 0) else "utf-8"
    else:
        raise ValueError("unsupported NPY revision")
    cursor = 8 + size_field
    count = int.from_bytes(raw[8:cursor], "little")
    if not 1 <= count <= MAX_HEADER_BYTES or cursor + count > len(raw):
        raise ValueError("invalid NPY header length")
    head = literal_eval(raw[cursor:cursor + count].decode(codec))
    if (type(head) is not dict or set(head) != {"descr", "fortran_order", "shape"}
            or head["fortran_order"] is not False or type(head["shape"]) is not tuple
            or type(head["descr"]) is not str
            or any(type(dim) is not int or not 1 <= dim <= 4096 for dim in head["shape"])):
        raise ValueError("invalid supported numeric NPY header")
    return head["descr"], head["shape"], raw[cursor + count:]


def reject_constant(value):
    raise ValueError(f"nonfinite JSON constant {value}")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def json_value(raw):
    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant)


def load_checkpoint(path):
    checkpoint = Path(path)
    if checkpoint.is_symlink() or not checkpoint.is_file() or checkpoint.stat().st_size > MAX_CHECKPOINT_BYTES:
        raise ValueError("checkpoint must be a regular file no larger than 16 MiB")
    with ZipFile(checkpoint) as archive:
        entries = archive.infolist()
        names = {entry.filename for entry in entries}
        if (len(entries) != len(MEMBERS) or names != {item + ".npy" for item in MEMBERS}
                or sum(entry.file_size for entry in entries) > MAX_CHECKPOINT_BYTES):
            raise ValueError("unsupported checkpoint archive")
        descr, shape, payload = read_record(archive.read("metadata.npy"))
        if (shape != () or not descr.startswith("<U") or not descr[2:].isdigit()
                or len(payload) != int(descr[2:]) * 4):
            raise ValueError("invalid scalar Unicode metadata record")
        metadata = json_value(payload.decode("utf-32-le").rstrip("\x00"))
        if type(metadata) is not dict:
            raise ValueError("invalid checkpoint metadata object")
        hidden = metadata.get("hidden")
        if type(hidden) is not int or not 1 <= hidden <= 128:
            raise ValueError("invalid B hidden width")
        shapes = {"w1": (34, hidden), "b1": (hidden,), "w2": (hidden, 1), "b2": (1,),
                  "mean": (34,), "scale": (34,)}
        arrays = {}
        for name in MEMBERS[:-1]:
            base = name.removeprefix("adam_first_").removeprefix("adam_second_")
            descr, shape, payload = read_record(archive.read(name + ".npy"))
            if descr != "<f8" or shape != shapes[base] or len(payload) != 8 * math.prod(shape):
                raise ValueError("invalid checkpoint tensor type or shape")
            values = array("d")
            values.frombytes(payload)
            if sys.byteorder != "little":
                values.byteswap()
            if not all(map(math.isfinite, values)):
                raise ValueError("nonfinite checkpoint tensor")
            if name in ADAM_SECOND and any(value < 0.0 for value in values):
                raise ValueError("invalid Adam second moment")
            if name in shapes:
                arrays[name] = values
    if any(value <= 0.0 for value in arrays["scale"]):
        raise ValueError("invalid B feature scales")
    return metadata, arrays
