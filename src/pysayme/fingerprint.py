"""Conservative content fingerprints for Python test parameters."""

import dataclasses
import enum
import hashlib
import pathlib
import struct
import types

import numpy as np


def _code(code):
    return (
        code.co_code,
        code.co_argcount,
        code.co_posonlyargcount,
        code.co_kwonlyargcount,
        code.co_flags,
        code.co_names,
        code.co_varnames,
        code.co_freevars,
        code.co_cellvars,
        code.co_exceptiontable,
        code.co_qualname,
        code.co_consts,
    )


def _parts(value):
    """Yield type-specific payload blocks, without user-defined representations."""
    kind = type(value)
    if kind in (str, bytes, int, bool, type(None), type(Ellipsis)):
        yield value if kind is bytes else str(value).encode("utf-8", "surrogatepass")
    elif kind in (float, complex):
        yield struct.pack(">dd", value.real, value.imag)
    elif kind in (pathlib.PosixPath, pathlib.PurePosixPath, pathlib.PureWindowsPath):
        yield _digest(value.parts)
    elif kind in (tuple, list, set, frozenset):
        children = map(_digest, value)
        yield from sorted(children) if kind in (set, frozenset) else children
    elif kind is dict:
        yield from map(_digest, value.items())
    elif kind is types.FunctionType:
        captured = tuple(cell.cell_contents for cell in value.__closure__ or ())
        yield _digest(
            (
                value.__module__,
                value.__qualname__,
                value.__code__,
                value.__defaults__,
                value.__kwdefaults__,
                captured,
            )
        )
    elif kind is types.CodeType:
        yield _digest(_code(value))
    elif isinstance(value, enum.Enum):
        yield _digest((value.name, value.value))
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            yield _digest((field.name, getattr(value, field.name)))
    elif kind is np.ndarray or isinstance(value, np.generic):
        dtype = value.dtype
        yield from _array(value, dtype)
    else:
        raise TypeError


def _array(value, dtype):
    if dtype.hasobject or dtype.fields or dtype.metadata:
        raise TypeError
    yield _digest((dtype.str, value.shape))
    yield memoryview(np.asarray(value).ravel().view(np.uint8))


def _digest(value):
    digest = hashlib.blake2b(digest_size=32)
    kind = type(value)
    for part in (kind.__module__, kind.__qualname__):
        digest.update(part.encode() + b"\0")
    for block in _parts(value):
        digest.update(struct.pack(">Q", len(block)))
        digest.update(block)
    return digest.digest()


def fingerprint(value: object) -> str | None:
    """Return a stable type-aware fingerprint, or None for unsupported inputs."""
    try:
        return _digest(value).hex()
    except Exception:  # pylint: disable=broad-exception-caught
        return None


fingerprint_value = fingerprint
