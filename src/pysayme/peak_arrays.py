"""Array storage diagnostics for peak focus."""

import ast
import functools
import linecache

import numpy as np

from .extract import parse_source


@functools.lru_cache(maxsize=128)
def repeat_sites(filename):
    """Source lines that build owners with ``repeat(arange(...), counts)``."""
    try:
        tree = parse_source("".join(linecache.getlines(filename)), filename)
    except (OSError, SyntaxError, ValueError):
        return frozenset()

    def call_name(node, name):
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == name
        )

    return frozenset(
        node.lineno
        for node in ast.walk(tree)
        if call_name(node, "repeat") and node.args and call_name(node.args[0], "arange")
    )


def smallest_dtype(lo, hi, dtype):
    """The smallest narrower integer dtype that contains the observed range."""
    for kind in (
        np.uint8,
        np.int8,
        np.uint16,
        np.int16,
        np.uint32,
        np.int32,
        np.uint64,
        np.int64,
    ):
        candidate = np.dtype(kind)
        if candidate.itemsize >= dtype.itemsize:
            continue
        limits = np.iinfo(candidate)
        if limits.min <= lo <= hi <= limits.max:
            return candidate.name
    return None


def packed_fields(arrays):
    """Likely bit fields beside a packed integer array, checked on bounded samples."""
    found = set()
    for packed in arrays:
        packed_range = packed.get("range")
        if not packed_range or packed_range[0] < 0 or not packed.get("sample"):
            continue
        packed_bits = np.dtype(packed["dtype"]).itemsize * 8
        related = []
        for field in arrays:
            field_range = field.get("range")
            samples = field.get("sample")
            same_size = field.get("shape") == packed.get("shape")
            usable = field_range and field_range[0] >= 0 and samples
            same_samples = len(samples or ()) == len(packed["sample"])
            if (
                field is packed
                or not same_size
                or not usable
                or not same_samples
                or field_range[0] == field_range[1]
            ):
                continue
            width = max(1, field_range[1].bit_length())
            if width >= packed_bits:
                continue
            mask = (1 << width) - 1
            if any(
                all(
                    ((value >> shift) & mask) == target
                    for value, target in zip(packed["sample"], samples)
                )
                for shift in range(packed_bits - width + 1)
            ):
                related.append(field)
        if len(related) >= 2:
            for field in related:
                found.add((packed.get("site"), field.get("site"), packed["bytes"]))
    return sorted(found, key=lambda item: -item[2])
