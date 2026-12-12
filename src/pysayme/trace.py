"""Find redundant computation by tracing a run: the same operation on the same bytes.

The static passes find code that duplicates other code. This finds computation that is
repeated: a function called twice on identical input does the work twice, whether or not
any source line is copied. The pysayme plugin uses it as an opt-in gate (``trace = true``
in ``[tool.pysayme]``, ``pytest --pysayme-trace``, ``pysayme check --trace``); it also works
as a context manager and as a report over trace files:

    with pysayme.trace.Trace() as trace:
        work()
    trace.dump("trace.jsonl")

    python -m pysayme.trace report .pysayme/trace.jsonl [--top 25] [--json]

It wraps numpy and scipy primitives that cost something (``PRIMITIVES``) and the functions
the settings name, and records for each call its op, its arguments' keys, the nearest
project frames that made it, each project frame's invocation (numbered through
``sys.monitoring``, so a repeat is keyed at the function both calls share), the process
and the wall time. An argument's key is its name and value: a scalar by value, an array
by a digest of its dtype, shape and bytes, a list, tuple, dict or dataclass by what it
holds. An argument
that cannot be keyed (an object with no value to read, a device tensor, an object array)
makes the whole call ``unkeyable``: it is counted but never reported, so it can neither
hide a repeat nor invent one. Arguments are keyed before the call, so a function that
overwrites its input is keyed by what it was given, and a call is keyed by signature, so
``fft(x, 8)`` and ``fft(x, n=8)`` are one op.

A run is the unit (one test, or one ``with Trace()`` block). The report has three sections:

- duplicates: the same op, parameters and input bytes more than once in a run, ranked by
  the time of every call after the first. Merge them by calling once, or cache.
- shared: duplicates made under more than one ``Trace.tag`` (a consumer such as a sensor
  or a pass), so work that several consumers repeat shows as one finding.
- siblings: the same op on the same input bytes under different parameters (a signal
  transformed at two sizes). They cannot merge as they stand, but one lower-level product
  may feed both.

A constant array (zeros, a DC level) repeats by coincidence and is left out. A traced call
made inside a traced call is the outer call's work. Traces nest, and threads are traced
independently.

Settings: the ``trace-*`` keys of ``[tool.pysayme]`` in ``pyproject.toml``, each overridden
by an environment variable. See ``docs/trace.md``.

| key | variable | meaning |
|---|---|---|
| ``trace-pure`` | ``REDUNDANCY_PURE`` | ``module:function`` to record: pure in their arguments |
| ``trace-primitives`` | ``REDUNDANCY_PRIMITIVES`` | more ``module:function`` to record |
| ``trace-forwarders`` | ``REDUNDANCY_FORWARDERS`` | files that only forward to a primitive |
| ``trace-ignore`` | ``REDUNDANCY_IGNORE`` | more argument names left out of every key |
| ``trace-output`` | ``REDUNDANCY_TRACE`` | the trace file a pytest run writes |
| ``trace-children`` | ``REDUNDANCY_CHILDREN`` | trace spawned interpreters too (default true) |

``REDUNDANCY_NO_JIT=1``, or ``no_jit()`` before the project is imported, runs numba kernels
as Python and records each as one op. Kernels then run at interpreter speed, so counts are
meaningful in that mode and times are not.

Arrays are digested in full, so a trace is a measurement run and never a default. This
module imports numpy and not pytest, as every interpreter a traced run spawns imports it.
"""

# The recorder reads a trace's per-thread depth, and the pytest hooks take the arguments
# pytest passes whether or not they are used.
# pylint: disable=protected-access,unused-argument,too-many-lines

from __future__ import annotations

import argparse
import atexit
import collections
import contextlib
import dataclasses
import decimal
import enum
import fractions
import functools
import glob
import hashlib
import importlib
import importlib.abc
import inspect
import itertools
import json
import multiprocessing.util
import os
import pathlib
import re
import sys
import sysconfig
import threading
import time
import tomllib
import types
import warnings
import weakref
from dataclasses import dataclass, field

import numpy as np

#: `module:attribute` of each costly primitive. Patched where its module is already
#: imported, and in every module that imported it by name. One that is not installed is
#: skipped; the settings' ``primitives`` add to these and must resolve.
PRIMITIVES = (
    "numpy:convolve",
    "numpy:correlate",
    "numpy:unwrap",
    "numpy:einsum",
    "numpy:polyfit",
    "numpy:interp",
    "numpy:median",
    "numpy:quantile",
    "numpy:percentile",
    "numpy:sort",
    "numpy:argsort",
    "numpy:unique",
    "numpy.fft:fft",
    "numpy.fft:ifft",
    "numpy.fft:rfft",
    "numpy.fft:irfft",
    "numpy.fft:fftn",
    "numpy.fft:ifftn",
    "numpy.linalg:lstsq",
    "numpy.linalg:solve",
    "numpy.linalg:norm",
    "scipy.fft:fft",
    "scipy.fft:ifft",
    "scipy.fft:rfft",
    "scipy.fft:irfft",
    "scipy.fft:fftn",
    "scipy.fft:ifftn",
    "scipy.fft:fft2",
    "scipy.fft:ifft2",
    "scipy.signal:convolve",
    "scipy.signal:correlate",
    "scipy.signal:fftconvolve",
    "scipy.signal:oaconvolve",
    "scipy.signal:resample",
    "scipy.signal:resample_poly",
    "scipy.signal:upfirdn",
    "scipy.signal:decimate",
    "scipy.signal:lfilter",
    "scipy.signal:sosfilt",
    "scipy.signal:filtfilt",
    "scipy.signal:sosfiltfilt",
    "scipy.signal:hilbert",
    "scipy.signal:find_peaks",
    "scipy.signal:welch",
    "scipy.signal:periodogram",
    "scipy.signal:csd",
    "scipy.signal:firwin",
    "scipy.signal:spectrogram",
    "scipy.signal:stft",
    "scipy.ndimage:uniform_filter1d",
    "scipy.ndimage:median_filter",
    "scipy.ndimage:minimum_filter1d",
    "scipy.ndimage:maximum_filter1d",
)
#: The trace file a pytest run writes, relative to the pyproject's directory.
OUTPUT = ".pysayme/trace.jsonl"
#: The fewest input bytes a repeat must have to be a gate finding.
MIN_BYTES = 4096
#: The prefix of a repeat's allowlist key.
REPEAT = "repeat:"
#: The fewest bytes a returned array must hold for ``trace-memory`` to profile it.
MEMORY_BYTES = 4096
#: Distinct live (dtype, shape) signatures held before the dead ones are swept.
MEMORY_LIVE = 4096
#: Live returned arrays of one signature a new one is compared with, newest first.
CANDIDATES = 32
#: How many times larger than the returned views of it a buffer must be for a ``retain:``
#: finding (``trace-retain-ratio``, the default), and to be recorded at all.
RETAIN_RATIO, RETAIN_FLOOR = 4, 2
#: The smallest buffer watched: what watching costs, not the gate.
RETAIN_BUFFER = 4096
#: Project returns between the checks of whether a candidate view alone keeps its base.
RETAIN_CHECK = 64
#: Candidate views held (by weak reference) at once; members of a returned container
#: searched for views, and how deep.
RETAIN_HELD, RETAIN_MEMBERS, RETAIN_DEPTH = 512, 32, 3
#: Elements of a float array whose distinct values are counted, and the most counted.
DISTINCT_SAMPLE, DISTINCT_MAX = 1 << 16, 256
#: Elements checked first when a float array is tested for an exact narrower form.
SAMPLE = 1024
#: Integer dtypes tried, narrowest first, for an integer array's values.
_NARROW_INTS = (np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32)
#: Frames a call site names, innermost first.
DEPTH = 3
#: Project frames a call keeps, innermost first: enough to reach the test function.
STACK = 16
#: The longest scalar worth keying as written; a longer one is keyed by its digest.
SCALAR = 200
#: Nesting a container argument may have before it is called unkeyable.
NESTING = 6
#: Calls a child holds before it writes them.
FLUSH_CALLS = 1000
#: Seconds a child holds its calls before it writes them.
FLUSH_S = 5.0
#: Elements compared at a time when a constant array is looked for.
BLOCK = 1 << 16
#: Types whose repr states their whole value, so a call holding one can be keyed by it.
_BY_REPR = (
    fractions.Fraction,
    decimal.Decimal,
    enum.Enum,
    slice,
    range,
    pathlib.PurePath,
    np.dtype,
)
_LISTS = ("pure", "primitives", "forwarders", "ignore")
#: Arguments that change how a result is computed or where it goes, not what it is: a call
#: with another value for one is the same work. ``overwrite_*`` is ignored as well.
IGNORED = ("out", "workers", "check_finite")
_LIBRARY = tuple(
    os.path.normpath(sysconfig.get_paths()[key])
    for key in ("stdlib", "platstdlib", "purelib", "platlib")
)
_SELF = os.path.abspath(__file__)
#: pysayme's own package: never a call site.
_HERE = os.path.dirname(_SELF)
#: What a traced process puts on its children's ``PYTHONPATH``: only ``sitecustomize.py``.
_CHILD = os.path.join(_HERE, "_child")
#: The pyproject.toml the settings are read from.
_SOURCE = {"pyproject": "pyproject.toml"}

#: The traces being recorded, innermost last; wrappers record on the last.
_STACK: list[Trace] = []
_LOCK = threading.RLock()
#: What is patched: `(holder, name, original)`, and each spec's original.
_PATCHED: list[tuple] = []
_WRAPPED: dict[str, object] = {}
#: Marks a method that a class inherited, which restoring deletes from the class.
_INHERITED = object()
#: The ``sys.monitoring`` tool id held while a trace is entered, or None.
_MONITOR: dict = {"tool": None}
#: Tool ids tried in turn: those CPython assigns to no one, then the profiler's and the
#: optimizer's. The debugger's (0) and coverage's (1) are never taken, so a traced run
#: leaves pdb and coverage free to register.
_TOOL_IDS = (3, 4, 2, 5)
#: The serial of each invocation of a project function: its ``id(frame)`` on each thread.
_INVOKED = threading.local()
_SERIALS = itertools.count(1)
#: Whether each file seen starting is project code, for the monitoring callback.
_PROJECT_FILES: dict = {}


def use(pyproject) -> None:
    """Read the settings from `pyproject` (else ``pyproject.toml`` in the working
    directory) from now on."""
    _SOURCE["pyproject"] = str(pyproject)
    settings.cache_clear()


@functools.cache
def settings() -> dict:
    """The settings: the ``trace-*`` keys of ``[tool.pysayme]``, then the environment.

    ``base`` is the directory a call's function is named relative to: the pyproject's.
    ``output`` is absolute.
    """
    table: dict = {}
    pyproject = _SOURCE["pyproject"]
    # A traced child takes its settings from the parent's environment, not from whatever
    # project its working directory happens to be in.
    child = "REDUNDANCY_CHILD_OUTPUT" in os.environ
    if os.path.isfile(pyproject) and not child:
        with open(pyproject, "rb") as handle:
            table = tomllib.load(handle).get("tool", {}).get("pysayme", {})
    base = (os.environ.get("REDUNDANCY_BASE") if child else None) or os.path.dirname(
        os.path.abspath(pyproject)
    )

    def listed(variable: str, key: str) -> tuple:
        text = os.environ.get(variable)
        found = text.split(",") if text is not None else table.get(f"trace-{key}", [])
        return tuple(one for one in found if one)

    children = os.environ.get("REDUNDANCY_CHILDREN")
    memory = os.environ.get("REDUNDANCY_MEMORY")
    output = os.environ.get("REDUNDANCY_TRACE") or os.path.join(
        base, table.get("trace-output", OUTPUT)
    )
    return {
        "pure": listed("REDUNDANCY_PURE", "pure"),
        "primitives": listed("REDUNDANCY_PRIMITIVES", "primitives"),
        "forwarders": listed("REDUNDANCY_FORWARDERS", "forwarders"),
        "ignore": listed("REDUNDANCY_IGNORE", "ignore"),
        "output": os.path.abspath(output),
        "children": (
            table.get("trace-children", True) if children is None else children != "0"
        ),
        "base": base,
        "memory": table.get("trace-memory", False) if memory is None else memory != "0",
    }


@dataclass
class Call:
    """One traced call."""

    op: str
    params: str
    inputs: tuple
    site: str
    pid: int
    seconds: float
    scope: str
    nbytes: int
    tag: str = ""
    unkeyable: bool = False
    #: The innermost project function, ``path:qualname`` relative to the settings' base.
    func: str = "?"
    #: The project frames the call was made under, outermost first, at most `STACK`:
    #: ``[func, line, serial]``, the serial naming the frame's invocation.
    stack: list = field(default_factory=list)
    #: Whether the serials name invocations exactly (``sys.monitoring`` was available).
    exact: bool = False


# -- keying ---------------------------------------------------------------------------------


class _Unkeyable(Exception):
    """An argument has no value the key can state."""


def _constant(flat: np.ndarray) -> bool:
    """Whether every element of a flat array equals its first, a block at a time."""
    for at in range(0, flat.size, BLOCK):
        if not (flat[at : at + BLOCK] == flat[0]).all():
            return False
    return True


def _root_bytes(view: np.ndarray) -> int:
    """The bytes of the buffer `view` lies in: its base array's, or the ``bytes``,
    ``bytearray`` or ``memoryview`` under it; 0 for a file mapping or a buffer of unknown
    size (they cost no resident memory, or cannot be told)."""
    base = view.base
    while isinstance(base, np.ndarray) and not base.flags.owndata:
        if base.base is None:
            break
        base = base.base
    if isinstance(base, np.memmap):
        return 0
    if isinstance(base, np.ndarray):
        return base.nbytes
    if isinstance(base, memoryview):
        return 0 if type(base.obj).__name__ == "mmap" else base.nbytes
    if isinstance(base, (bytes, bytearray)):
        return len(base)
    return 0


# pylint: disable-next=too-many-branches
def _views(value, where: str = "", depth: int = 0, out=None) -> list:
    """`(where, array)` of the arrays in a returned value that are views of another
    buffer: the value itself (``""``), a member (``[i]``, ``["key"]``) or an attribute
    (``.name``), `RETAIN_DEPTH` levels down."""
    out = [] if out is None else out
    if isinstance(value, np.ndarray):
        if value.base is not None and not value.dtype.hasobject:
            out.append((where, value))
        return out
    if depth >= RETAIN_DEPTH or len(out) >= RETAIN_MEMBERS:
        return out
    if isinstance(value, tuple):
        for at, one in enumerate(value[:RETAIN_MEMBERS]):
            _views(one, f"{where}[{at}]", depth + 1, out)
    elif isinstance(value, list):  # its members are alike: one name for them all
        for one in value[:RETAIN_MEMBERS]:
            _views(one, f"{where}[*]", depth + 1, out)
    elif isinstance(value, dict):
        for key, one in list(value.items())[:RETAIN_MEMBERS]:
            if isinstance(key, (str, int)):
                _views(one, f"{where}[{key!r}]", depth + 1, out)
    elif not isinstance(
        value, (str, bytes, int, float, complex, type, types.ModuleType)
    ):
        fields = getattr(value, "__dict__", None)
        if isinstance(fields, dict):
            for key, one in list(fields.items())[:RETAIN_MEMBERS]:
                _views(one, f"{where}.{key}", depth + 1, out)
    return out


def _repeated(value: np.ndarray, axis: int) -> bool:
    """Whether every slice of `value` along `axis` equals its first (NaN equal to NaN):
    the array is a materialized broadcast along that axis. The second slice is compared
    first, so most arrays are rejected after one slice."""
    first = np.take(value, [0], axis=axis)
    nan = value.dtype.kind in "fc"
    if not np.array_equal(np.take(value, [1], axis=axis), first, equal_nan=nan):
        return False
    with np.errstate(invalid="ignore"):
        same = value == first
        if nan:
            same |= np.isnan(value) & np.isnan(first)
    return bool(same.all())


def _structure(got: dict, value: np.ndarray) -> None:
    """Count, into a narrowing record, the returns whose every element is equal
    (``constant``) and, per axis of an array of two or more dimensions, the returns at which
    the axis is longer than one (``seen``) and those at which every slice along it is equal
    (``held``)."""
    if not value.size:
        return
    flat = value.reshape(-1)
    if value.dtype.kind in "fc" and np.isnan(flat[0]):
        return
    if _constant(flat):
        got["constant"] = got.get("constant", 0) + 1
        return
    if value.ndim < 2:
        return
    axes = got.setdefault("axes", {})
    for axis, length in enumerate(value.shape):
        if length > 1:
            counts = axes.setdefault(str(axis), [0, 0])
            counts[0] += 1
            counts[1] += _repeated(value, axis)


def _digest(value: np.ndarray) -> str:
    """A content digest of an array: dtype, shape and bytes, ``C:`` first if it is constant."""
    held = np.ascontiguousarray(value)
    flat = held.reshape(-1)
    constant = flat.size > 1 and _constant(flat)
    named = f"{held.dtype.str}{held.shape}".encode()
    digest = hashlib.blake2b(flat.view(np.uint8), key=named[:64], digest_size=12)
    return ("C:" if constant else "") + digest.hexdigest()


def _text(value) -> str:
    """A scalar as written, or its digest where it is long."""
    text = repr(value)
    if len(text) < SCALAR:
        return text
    return "#" + hashlib.blake2b(text.encode(), digest_size=8).hexdigest()


def _array(value, path: str, scalars: list, arrays: list) -> int:
    """Key an array-like; its bytes bring `value` to a number of bytes."""
    if not isinstance(value, np.ndarray):
        try:
            value = np.asarray(value)
        except Exception as bad:  # pylint: disable=broad-exception-caught
            raise _Unkeyable(path) from bad
    if value.dtype.hasobject:
        raise _Unkeyable(path)
    arrays.append(_digest(value))
    return value.nbytes


def _members(value) -> list[tuple[str, object]] | None:
    """The `(path suffix, member)` pairs of a container, None for anything else."""
    if isinstance(value, (tuple, list)):
        return [(f"[{at}]", one) for at, one in enumerate(value)]
    if isinstance(value, dict):
        return [(f"[{key!r}]", value[key]) for key in sorted(value, key=repr)]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [
            (f".{one.name}", getattr(value, one.name))
            for one in dataclasses.fields(value)
        ]
    return None


def _walk(value, path: str, scalars: list, arrays: list, depth: int = 0) -> int:
    """Key `value` into `scalars` and `arrays`; the bytes of the arrays it holds."""
    if depth > NESTING:
        raise _Unkeyable(path)
    if isinstance(value, np.ndarray) or (
        hasattr(value, "__array__") and not isinstance(value, np.generic)
    ):
        return _array(value, path, scalars, arrays)
    members = _members(value)
    if members is not None:
        scalars.append(f"{path}:{type(value).__name__}{len(members)}")
        return sum(
            _walk(one, path + at, scalars, arrays, depth + 1) for at, one in members
        )
    if value is None or isinstance(
        value, (bool, int, float, complex, str, bytes, np.generic)
    ):
        scalars.append(f"{path}={_text(value)}")
    elif isinstance(value, _BY_REPR):
        scalars.append(f"{path}={_text(value)}")
    elif isinstance(value, types.FunctionType):
        scalars.append(
            f"{path}={value.__module__}.{value.__qualname__}#{_code(value.__code__)}"
        )
        held = [
            (f".closure[{at}]", _cell(cell, path))
            for at, cell in enumerate(value.__closure__ or ())
        ]
        held += [(".defaults", value.__defaults__ or ())]
        held += [(".kwdefaults", value.__kwdefaults__ or {})]
        return sum(
            _walk(one, path + at, scalars, arrays, depth + 1) for at, one in held
        )
    elif isinstance(value, (types.BuiltinFunctionType, type)):
        scalars.append(
            f"{path}={getattr(value, '__module__', '')}.{value.__qualname__}"
        )
    else:
        raise _Unkeyable(path)
    return 0


@functools.cache
def _code(code: types.CodeType) -> str:
    """A short name for what a function does, so two lambdas on one line are two."""
    constants = repr([one for one in code.co_consts if not hasattr(one, "co_code")])
    blob = code.co_code + constants.encode() + repr(code.co_names).encode()
    return hashlib.blake2b(blob, digest_size=6).hexdigest()


def _cell(cell, path: str):
    """What a closure cell holds; a cell not yet filled leaves the call unkeyable."""
    try:
        return cell.cell_contents
    except ValueError as empty:
        raise _Unkeyable(path) from empty


def _binder(function):
    """`bind(args, kwargs) -> {name: value}` of `function`'s signature, with defaults
    applied; None where the signature cannot be read or does not fit the call."""
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return None

    def bind(args: tuple, kwargs: dict):
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError:
            return None
        bound.apply_defaults()
        return bound.arguments

    return bind


def _named(bind, args: tuple, kwargs: dict) -> list[tuple[str, object]]:
    """`(name, value)` of each argument: bound to the signature, else by position then name."""
    bound = bind(args, kwargs) if bind is not None else None
    if bound is not None:
        return list(bound.items())
    return [(f"#{at}", one) for at, one in enumerate(args)] + sorted(kwargs.items())


def _key(bind, args: tuple, kwargs: dict) -> tuple[str, tuple, int, bool]:
    """`(params, inputs, nbytes, unkeyable)` of a call, read before it runs.

    An ``out`` argument is where the result goes, and ``overwrite_*``, ``workers`` and
    ``check_finite`` are how it is computed, not what from, so none is part of the key
    (the ``ignore`` setting adds more).
    """
    left = IGNORED + settings()["ignore"]
    scalars: list = []
    arrays: list = []
    size = 0
    try:
        for name, value in _named(bind, args, kwargs):
            if name not in left and not name.startswith("overwrite_"):
                size += _walk(value, name, scalars, arrays)
    except _Unkeyable:
        return "", (), 0, True
    return ",".join(scalars), tuple(arrays), size, False


# -- the trace --------------------------------------------------------------------------------


def _project(name: str) -> bool:
    """Whether a frame's file is project code: not pysayme, the standard library or an
    installed package."""
    path = os.path.normpath(name)
    return (
        os.path.isabs(name)
        and not path.startswith(_HERE + os.sep)
        and not path.startswith(_LIBRARY)
    )


# -- invocations -----------------------------------------------------------------------------


def _invocations() -> dict:
    """This thread's ``id(frame) -> serial`` of the project frames that started."""
    held = getattr(_INVOKED, "frames", None)
    if held is None:
        held = _INVOKED.frames = {}
    return held


def _started(code, _offset):
    """``PY_START``: a project function's new invocation takes a new serial, so a frame
    address reused after a frame exits names a new invocation. A library's code stops
    reporting after its first start."""
    try:
        project = _PROJECT_FILES.get(code.co_filename)
        if project is None:
            project = _PROJECT_FILES[code.co_filename] = _project(code.co_filename)
        if not project:
            return sys.monitoring.DISABLE
        _invocations()[id(sys._getframe(1))] = next(_SERIALS)
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    return None


def _fits(value: np.ndarray) -> str:  # pylint: disable=too-many-return-statements
    """The narrowest dtype (as `dtype.str`) that holds every value of `value` exactly: a
    smaller integer type (or bool) for integers, ``float32`` for a ``float64`` that
    round-trips through it, the real part's for a complex array whose imaginary part is
    zero, ``complex64`` for a ``complex128`` that round-trips. Floats are never offered an
    integer type: that would change what division and overflow do."""
    kind = value.dtype.kind
    if value.size == 0:
        return value.dtype.str
    if kind in "iu":
        low, high = int(value.min()), int(value.max())
        if low >= 0 and high <= 1:
            return np.dtype(np.bool_).str
        for one in _NARROW_INTS:
            info = np.iinfo(one)
            if info.min <= low and high <= info.max:
                found = np.dtype(one)
                return found.str if found.itemsize < value.itemsize else value.dtype.str
        return value.dtype.str
    if kind == "f" and value.itemsize > 4:
        return "<f4" if _exact(value, np.float32) else value.dtype.str
    if kind == "c":
        if not value.imag.any():
            return _fits(np.ascontiguousarray(value.real))
        if value.itemsize > 8 and _exact(value, np.complex64):
            return np.dtype(np.complex64).str
    return value.dtype.str


def _exact(value: np.ndarray, narrow) -> bool:
    """Whether `value` round-trips through dtype `narrow` unchanged, a sample first."""
    flat = value.reshape(-1)
    for part in (flat[:SAMPLE], flat):
        with np.errstate(all="ignore"):
            back = part.astype(narrow).astype(value.dtype)
        if not np.array_equal(back, part, equal_nan=True):
            return False
    return True


def _equal(one: np.ndarray, other: np.ndarray) -> bool:
    """Whether two arrays of one dtype and shape hold the same values, a sample first."""
    left, right = one.reshape(-1), other.reshape(-1)
    for at in (SAMPLE, left.size):
        if not np.array_equal(left[:at], right[:at], equal_nan=left.dtype.kind in "fc"):
            return False
    return True


def _given(frame, code) -> set:
    """The dtypes (as `dtype.str`) of the arrays a returning frame was given: its arguments,
    and the arrays in a list, tuple or dict argument. A return of one of these dtypes is
    the width the function was handed, not one it chose."""
    names = code.co_varnames[
        : code.co_argcount
        + code.co_kwonlyargcount
        + bool(code.co_flags & inspect.CO_VARARGS)  # pylint: disable=no-member
        + bool(code.co_flags & inspect.CO_VARKEYWORDS)  # pylint: disable=no-member
    ]
    seen = set()
    for name in names:
        value = frame.f_locals.get(name)
        parts = (
            value.values()
            if isinstance(value, dict)
            else (value if isinstance(value, (list, tuple)) else (value,))
        )
        seen.update(one.dtype.str for one in parts if isinstance(one, np.ndarray))
    return seen


def returned_arrays(value) -> list:
    """`(position, array)` of the arrays a function returned: itself (position -1), or
    the members of a tuple."""
    if isinstance(value, np.ndarray):
        return [(-1, value)]
    if type(value) is tuple:  # pylint: disable=unidiomatic-typecheck
        return [
            (at, one) for at, one in enumerate(value) if isinstance(one, np.ndarray)
        ]
    return []


def _returned(code, _offset, value):
    """``PY_RETURN`` (with ``trace-memory``): profile the arrays a project function returns,
    alone or in a tuple: their narrowest exact dtype and whether a live array already holds
    their bytes. A library's code stops reporting after its first return."""
    try:
        project = _PROJECT_FILES.get(code.co_filename)
        if project is None:
            project = _PROJECT_FILES[code.co_filename] = _project(code.co_filename)
        if not project:
            return sys.monitoring.DISABLE
        trace = _top()
        if trace is None or trace.depth():
            return None
        held = [
            (at, one)
            for at, one in returned_arrays(value)
            if one.nbytes >= MEMORY_BYTES and not one.dtype.hasobject
        ]
        views = _views(value)
        trace.returns += 1
        if held or views or trace.returns % RETAIN_CHECK == 0:
            given = _given(sys._getframe(1), code) if held else set()
            func = (
                f"{_relative(code.co_filename, settings()['base'])}:{code.co_qualname}"
            )
            trace._local.depth = 1
            try:
                if held:
                    trace.profile(func, held, given)
                if views:
                    trace.retain(func, views)
                if trace.returns % RETAIN_CHECK == 0:
                    trace.check_retained()
            finally:
                trace._local.depth = 0
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    return None


def _monitor() -> bool:
    """Number invocations from now on; whether a ``sys.monitoring`` tool id was free."""
    global _INVOKED  # pylint: disable=global-statement
    if _MONITOR["tool"] is not None:
        return True
    monitoring = sys.monitoring
    for tool in _TOOL_IDS:
        try:
            monitoring.use_tool_id(tool, "pysayme.trace")
        except ValueError:
            continue
        _INVOKED = threading.local()
        _PROJECT_FILES.clear()
        monitoring.register_callback(tool, monitoring.events.PY_START, _started)
        events = monitoring.events.PY_START
        if settings()["memory"]:
            monitoring.register_callback(tool, monitoring.events.PY_RETURN, _returned)
            events |= monitoring.events.PY_RETURN
        monitoring.set_events(tool, events)
        # Code a disabled event left silent under an earlier trace reports again.
        monitoring.restart_events()
        _MONITOR["tool"] = tool
        return True
    return False


def _unmonitor() -> None:
    """Stop numbering invocations and free the tool id."""
    tool = _MONITOR["tool"]
    if tool is None:
        return
    monitoring = sys.monitoring
    monitoring.set_events(tool, 0)
    monitoring.register_callback(tool, monitoring.events.PY_START, None)
    monitoring.register_callback(tool, monitoring.events.PY_RETURN, None)
    monitoring.free_tool_id(tool)
    _MONITOR["tool"] = None


def _serial(frame) -> int:
    """The serial of `frame`'s invocation (0: not numbered). A frame that started before
    numbering began takes one the first time it is asked for."""
    if _MONITOR["tool"] is None:
        return 0
    frames = _invocations()
    serial = frames.get(id(frame))
    if serial is None:
        serial = frames[id(frame)] = next(_SERIALS)
    return serial


@functools.cache
def _relative(name: str, base: str) -> str:
    return pathlib.Path(os.path.relpath(name, base)).as_posix()


def _where(frame) -> tuple[str, str, list, bool]:
    """`(site, func, stack, exact)` from `frame` out: the nearest project frames, innermost
    first (``a.py:9<b.py:4``); the innermost one's function as ``path:qualname``, its path
    relative to the settings' base; the project frames as `Call.stack` has them; and
    whether their serials are exact. A line number would change with every unrelated edit,
    so a function is what an allowlist names."""
    forwarders = settings()["forwarders"]
    base = settings()["base"]
    path = []
    stack = []
    while frame is not None and len(stack) < STACK:
        name = frame.f_code.co_filename
        if _project(name) and not name.endswith(forwarders):
            if len(path) < DEPTH:
                path.append(f"{os.path.relpath(name)}:{frame.f_lineno}")
            func = f"{_relative(name, base)}:{frame.f_code.co_qualname}"
            stack.append([func, frame.f_lineno, _serial(frame)])
        frame = frame.f_back
    stack.reverse()
    exact = _MONITOR["tool"] is not None
    return "<".join(path) or "?", stack[-1][0] if stack else "?", stack, exact


@dataclass
class Trace:
    """The calls made while it is entered, by scope and tag.

    `output` is where `dump` writes. With `children`, interpreters this process spawns while
    the trace is entered are traced too, into ``output.child-<pid>``.
    """

    calls: list = field(default_factory=list)
    output: str = field(default_factory=lambda: settings()["output"])
    children: bool = False
    #: What a call is counted within: a test, a block (set by the caller).
    _scope: str = "-"
    #: Who is running (a sensor, a pass): what a repeat is counted across.
    _tag: str = ""
    #: What `__enter__` changed in the environment, to put back.
    _env: dict = field(default_factory=dict)
    _local: threading.local = field(default_factory=threading.local)
    #: Errors recording a call raised; a trace never lets one reach the traced code.
    errors: int = 0
    #: With a number, `record` appends the calls to `output` when that many are held, or
    #: when `FLUSH_S` has passed, so a worker that is killed loses little.
    flush: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _flushed: float = field(default_factory=time.monotonic)
    #: With ``trace-memory``: `(func, index, dtype) -> profile` of the arrays project
    #: functions returned, and `(func, held) -> count` of the replicas among them.
    memory: dict = field(default_factory=dict)
    replicas: dict = field(default_factory=dict)
    #: digest -> `[(weakref, func)]` of the live returned arrays holding those bytes.
    _live: dict = field(default_factory=dict)
    #: `(func, where) -> profile` of the returned views of a much larger buffer, and the
    #: candidates still to be checked: `id(view) -> (weakref, (func, where))`.
    retained: dict = field(default_factory=dict)
    _pending: dict = field(default_factory=dict)
    #: Project returns seen (with ``trace-memory``), for the retention check's cadence.
    returns: int = 0

    @property
    def scope(self) -> str:
        return self._scope

    @scope.setter
    def scope(self, value: str) -> None:
        if self._pending:
            self.check_retained()
        self._scope = value
        self._export("REDUNDANCY_SCOPE", value)

    @property
    def tag(self) -> str:
        return self._tag

    @tag.setter
    def tag(self, value: str) -> None:
        self._tag = value
        self._export("REDUNDANCY_TAG", value)

    def _export(self, name: str, value: str) -> None:
        """Hand a spawned interpreter the scope or tag it starts in."""
        if self.children and self._env:
            os.environ[name] = value

    def depth(self) -> int:
        """How many traced calls this thread is inside."""
        return getattr(self._local, "depth", 0)

    def record(self, op: str, key: tuple, where: tuple, seconds: float) -> None:
        """Append a call made at `where` (`_where`), whatever goes wrong: a trace is
        never the reason a run fails."""
        try:
            params, inputs, size, unkeyable = key
            site, func, stack, exact = where
            call = Call(
                op,
                params,
                inputs,
                site,
                os.getpid(),
                seconds,
                self._scope,
                size,
                self._tag,
                unkeyable,
                func,
                stack,
                exact,
            )
            with self._lock:
                self.calls.append(call)
                due = self.flush and (
                    len(self.calls) >= self.flush
                    or time.monotonic() - self._flushed > FLUSH_S
                )
            if due:
                self.dump()
        except Exception:  # pylint: disable=broad-exception-caught
            self.errors += 1

    def profile(self, func: str, held: list, given: set = frozenset()) -> None:
        """Record the `(index, array)` pairs project function `func` returned. The width
        of an array of a dtype among `given` (`_given`) is its caller's: it is not
        profiled, but its bytes are still compared with the live arrays."""
        depth = self.depth()
        self._local.depth = depth + 1  # a primitive used here (np.unique) is not a call
        try:
            with self._lock:
                self._profile(func, held, given)
        finally:
            self._local.depth = depth

    def _profile(self, func: str, held: list, given) -> None:
        for at, value in held:
            kind = value.dtype.str
            if kind not in given:
                self._narrow(func, at, kind, value)
            self._replica(func, value)
        if len(self._live) > MEMORY_LIVE:
            self._live = {
                key: refs
                for key, refs in self._live.items()
                if any(ref() is not None for ref, _ in refs)
            }

    def _narrow(self, func: str, at: int, kind: str, value: np.ndarray) -> None:
        """Profile one returned array: its narrowest exact dtype (joined over calls), and
        what says whether that width is the code's or the tests': for an integer array the
        largest magnitude at each size it was returned at; for a float array that fits
        ``float32``, the number of distinct values and how often each recurs (``reuse``,
        elements per distinct value, the least over calls)."""
        fits = _fits(value)
        got = self.memory.setdefault(
            (func, at, kind),
            {"fits": fits, "calls": 0, "bytes": 0, "scopes": set(), "sizes": {},
             "distinct": 0},
        )  # fmt: skip
        if got["calls"]:
            got["fits"] = np.promote_types(got["fits"], fits).str
        got["calls"] += 1
        got["bytes"] = max(got["bytes"], value.nbytes)
        got["scopes"].add(self._scope)
        _structure(got, value)
        if value.dtype.kind in "iu" and value.size:
            size = str(value.size)
            peak = max(abs(int(value.min())), abs(int(value.max())))
            sizes = got["sizes"]
            if size in sizes or len(sizes) < CANDIDATES:
                sizes[size] = max(sizes.get(size, 0), peak)
        elif value.dtype.kind == "f" and np.dtype(fits).itemsize < value.itemsize:
            sample = value.reshape(-1)[:DISTINCT_SAMPLE]
            count = min(np.unique(sample).size, DISTINCT_MAX + 1)
            got["distinct"] = max(got["distinct"], count)
            reuse = sample.size // count
            got["reuse"] = min(got.get("reuse", reuse), reuse)

    def _replica(self, func: str, value: np.ndarray) -> None:
        """Compare a returned array with the live returned arrays of its dtype and shape,
        newest first, by value now: one equal to it that shares no memory with it is a
        replica. Nothing is digested, and a held array written since it was returned is
        compared as it is now."""
        signature = (value.dtype.str, value.shape)
        live = [
            (ref, one)
            for ref, one in self._live.get(signature, ())
            if ref() is not None
        ]
        match = None
        for ref, held in reversed(live):
            other = ref()
            if other is value or np.may_share_memory(other, value):
                self._live[signature] = live
                return
            if match is None and _equal(other, value):
                match = held
        if match is not None and not _constant(value.reshape(-1)):
            got = self.replicas.setdefault(
                (func, match), {"count": 0, "bytes": 0, "scopes": set()}
            )
            got["count"] += 1
            got["bytes"] = max(got["bytes"], value.nbytes)
            got["scopes"].add(self._scope)
        live.append((weakref.ref(value), func))
        self._live[signature] = live[-CANDIDATES:]

    def retain(self, func: str, views: list) -> None:
        """Note the returned views whose buffer is at least `RETAIN_FLOOR` times their size
        (and `RETAIN_BUFFER` bytes) as retention candidates, each once however many project
        functions pass it on: it is the first (innermost) function's."""
        with self._lock:
            for where, view in views:
                size = _root_bytes(view)
                if size < max(RETAIN_FLOOR * view.nbytes, RETAIN_BUFFER):
                    continue
                held = self._pending.get(id(view))
                if held is not None and held[0]() is view:
                    continue
                got = self.retained.setdefault(
                    (func, where),
                    {"calls": 0, "view": 0, "root": 0, "held": 0, "drag": 0,
                     "ratio": 0.0, "scopes": set()},
                )  # fmt: skip
                got["calls"] += 1
                if size > got["root"]:
                    got["root"], got["view"] = size, view.nbytes
                if len(self._pending) < RETAIN_HELD:
                    self._pending[id(view)] = (weakref.ref(view), (func, where))

    def check_retained(self) -> None:
        """Confirm the candidate views still alive that alone keep their base alive: every
        reference to the base is one of those views'. Any other holder (a name, a
        container, a view that is no candidate) leaves it unconfirmed, for now. A
        confirmation adds the buffer's bytes to the candidate's ``drag``, and keeps the
        largest buffer-to-views ratio confirmed (``ratio``), which the gate compares."""
        with self._lock:
            groups: dict = collections.defaultdict(list)
            alive = {}
            for key, (ref, where) in self._pending.items():
                view = ref()
                if view is not None:
                    alive[key] = (ref, where)
                    groups[id(view.base)].append((view, where))
                    del view
            self._pending = alive
            for members in groups.values():
                base = members[0][0].base
                others = sys.getrefcount(base) - 2  # the argument and `base`
                del base
                if others != len(members):
                    continue
                # The views together: many windows of one buffer may cover it.
                size = _root_bytes(members[0][0])
                kept = sum(view.nbytes for view, _ in members)
                if size < RETAIN_FLOOR * kept:
                    continue
                ratio = size / max(kept, 1)
                for where in {where for _, where in members}:
                    got = self.retained.get(where)
                    if got is not None:
                        got["held"] += 1
                        got["drag"] += size - kept
                        got["ratio"] = max(got["ratio"], ratio)
                        got["scopes"].add(self._scope)
            del groups

    def _memory_lines(self) -> list[dict]:
        """The memory records held, as `read_memory` reads them, and forget them."""
        out = [
            {"kind": "narrow", "func": func, "index": at, "dtype": kind,
             **{**got, "scopes": sorted(got["scopes"])}}
            for (func, at, kind), got in self.memory.items()
        ] + [
            {"kind": "replica", "func": func, "held": held,
             **{**got, "scopes": sorted(got["scopes"])}}
            for (func, held), got in self.replicas.items()
        ] + [
            {"kind": "retain", "func": func, "where": where,
             **{**got, "scopes": sorted(got["scopes"])}}
            for (func, where), got in self.retained.items()
        ]  # fmt: skip
        self.memory, self.replicas, self.retained = {}, {}, {}
        return out

    def patch_all(self, load: bool = True) -> list[str]:
        """Wrap every primitive and every function the settings name whose module is
        imported, and with `load` import the ones the settings name; the names the settings
        insist on that did not resolve. What is imported later is wrapped when it loads.
        """
        insisted = settings()["pure"] + settings()["primitives"]
        held = self.depth()
        self._local.depth = held + 1  # importing a module is not a traced call
        try:
            for spec in PRIMITIVES:
                _patch(spec, load=False)
            return [spec for spec in insisted if not _patch(spec, load=load)]
        finally:
            self._local.depth = held

    def __enter__(self) -> Trace:
        with _LOCK:
            _STACK.append(self)
            if _HOOK not in sys.meta_path:
                sys.meta_path.insert(0, _HOOK)
            _monitor()
            self.patch_all(load=False)
        if self.children:
            self._env = {
                name: os.environ.get(name)
                for name in (
                    "REDUNDANCY_CHILD_OUTPUT",
                    "REDUNDANCY_SCOPE",
                    "REDUNDANCY_TAG",
                    "REDUNDANCY_BASE",
                    "REDUNDANCY_MEMORY",
                    "PYTHONPATH",
                    *(f"REDUNDANCY_{key.upper()}" for key in _LISTS),
                )
            }
            # The child reads its settings from here, not from its own working directory.
            for key in _LISTS:
                os.environ[f"REDUNDANCY_{key.upper()}"] = ",".join(settings()[key])
            os.environ["REDUNDANCY_CHILD_OUTPUT"] = os.path.abspath(self.output)
            os.environ["REDUNDANCY_SCOPE"] = self._scope
            os.environ["REDUNDANCY_TAG"] = self._tag
            os.environ["REDUNDANCY_BASE"] = settings()["base"]
            os.environ["REDUNDANCY_MEMORY"] = "1" if settings()["memory"] else "0"
            ahead = os.environ.get("PYTHONPATH")
            os.environ["PYTHONPATH"] = _CHILD + (os.pathsep + ahead if ahead else "")
        _warn_compiled()
        return self

    def __exit__(self, *_) -> None:
        for name, value in self._env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self._env = {}
        with _LOCK:
            if self in _STACK:
                _STACK.remove(self)
            if not _STACK:
                _restore()

    def dump(self, path: str | None = None) -> None:
        """Append the calls to `path` (else `output`) as JSON lines, and forget them."""
        if self._pending:
            self.check_retained()
        with self._lock:
            held, self.calls = self.calls, []
            self._flushed = time.monotonic()
            memory = self._memory_lines()
        if held or memory:
            where = path or self.output
            os.makedirs(os.path.dirname(os.path.abspath(where)), exist_ok=True)
            with open(where, "a", encoding="utf-8") as out:
                out.writelines(json.dumps(one.__dict__) + "\n" for one in held)
                out.writelines(json.dumps(one) + "\n" for one in memory)


def _top() -> Trace | None:
    """The trace recording now."""
    return _STACK[-1] if _STACK else None


def _recorded(op: str, function):
    """`function` recording each call as `op` on the trace recording now (none: unrecorded).

    A recorded call made inside a recorded call, on the same thread, is the outer call's
    work, so a kernel's own numpy calls are not ops of their own and a kernel run twice on
    the same bytes is one duplicate and not a pile of small ones.
    """
    bind = _binder(function)

    @functools.wraps(function)
    def traced(*args, **kwargs):
        trace = _top()
        if trace is None or trace.depth():
            return function(*args, **kwargs)
        trace._local.depth = 1
        try:
            where = _where(sys._getframe(1))
            try:
                key = _key(bind, args, kwargs)
            except Exception:  # pylint: disable=broad-exception-caught
                key = ("", (), 0, True)  # an argument that fails to key is unkeyable
            begin = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                trace.record(op, key, where, time.perf_counter() - begin)
        finally:
            trace._local.depth = 0

    traced.__redundancy_wrapped__ = function
    return traced


def _wrap(spec: str, original):
    """`original` recorded; a memoised function is recorded beneath its cache, so a cache
    hit is not a repeat and only the calls that did the work are."""
    if hasattr(original, "cache_parameters") and hasattr(original, "__wrapped__"):
        inner = _recorded(spec, original.__wrapped__)
        wrapped = functools.lru_cache(**original.cache_parameters())(inner)
        wrapped.__redundancy_wrapped__ = original
        return wrapped
    return _recorded(spec, original)


def _resolve(spec: str, load: bool):
    """`(owner, name, original)` of ``module:attribute``, where `attribute` may be dotted
    (``Class.method``); None where it does not resolve, where `load` is off and its module
    is not imported, or where it is not a function (a property, say, which wrapping would
    turn into a method)."""
    module, attribute = spec.split(":")
    try:
        owner = importlib.import_module(module) if load else sys.modules.get(module)
        if owner is None:
            return None
        *parents, name = attribute.split(".")
        for one in parents:
            owner = getattr(owner, one)
        if isinstance(owner, type):
            # The descriptor as the class holds it, inherited or not: a static or class
            # method looked up with `getattr` comes back unwrapped.
            original = inspect.getattr_static(owner, name)
            if not isinstance(
                original, (types.FunctionType, staticmethod, classmethod)
            ):
                return None
        else:
            original = getattr(owner, name)
            if not callable(original):
                return None
    except (ImportError, AttributeError):
        return None
    return owner, name, original


def _patch(spec: str, load: bool = True) -> bool:
    """Wrap `module:attribute` where it lives and in every module that holds it, under any
    name; whether it resolved. A method (``module:Class.method``) is replaced on its class
    and keeps being a static or class method."""
    with _LOCK:
        if spec in _WRAPPED:
            return True
        found = _resolve(spec, load)
        if found is None:
            return False
        owner, name, original = found
        if isinstance(owner, type):
            inherited = name not in vars(owner)
            descriptor = (
                original if isinstance(original, (staticmethod, classmethod)) else None
            )
            wrapped = _wrap(spec, descriptor.__func__ if descriptor else original)
            if descriptor:
                wrapped = type(descriptor)(wrapped)
            setattr(owner, name, wrapped)
            _PATCHED.append((owner, name, _INHERITED if inherited else original))
            _WRAPPED[spec] = original
            return True
        wrapped = _wrap(spec, original)
        _WRAPPED[spec] = original
        for holder in list(sys.modules.values()):
            if not isinstance(holder, types.ModuleType):
                continue
            for held, value in list(vars(holder).items()):
                if value is original:
                    setattr(holder, held, wrapped)
                    _PATCHED.append((holder, held, original))
        return True


def _restore() -> None:
    """Put every patched name back."""
    for holder, name, original in reversed(_PATCHED):
        if original is _INHERITED:
            delattr(holder, name)
        else:
            setattr(holder, name, original)
    _PATCHED.clear()
    _WRAPPED.clear()
    if _HOOK in sys.meta_path:
        sys.meta_path.remove(_HOOK)
    _unmonitor()


# -- modules imported while tracing ----------------------------------------------------------


def _loaded(name: str) -> None:
    """Wrap what the settings and `PRIMITIVES` name in module `name`, which just loaded."""
    trace = _top()
    held = trace.depth() if trace else 0
    if trace:
        trace._local.depth = held + 1  # looking a name up may import a submodule
    try:
        for spec in (*PRIMITIVES, *settings()["pure"], *settings()["primitives"]):
            if spec.split(":")[0] == name:
                _patch(spec, load=False)
    finally:
        if trace:
            trace._local.depth = held


class _Import(importlib.abc.MetaPathFinder):
    """While a trace is entered, importing a library is not a traced call (importing project
    code is: that is the work of collection), and a module that holds a name to wrap is
    wrapped as soon as it has loaded: coverage does not depend on whether the
    project imported scipy before the trace began, and a spawned interpreter, which starts
    tracing before the project's imports, sees everything it imports."""

    def __init__(self) -> None:
        self._finding = threading.local()

    def find_spec(self, fullname, path=None, target=None):
        """The spec the other finders would give, its loader wrapped."""
        busy = self._finding.__dict__.setdefault("names", set())
        if fullname in busy or not _STACK:
            return None
        busy.add(fullname)
        try:
            for finder in sys.meta_path:
                find = getattr(finder, "find_spec", None)
                if finder is self or find is None:
                    continue
                spec = find(fullname, path, target)
                if spec is not None:
                    self._wrap(spec)
                    return spec
        finally:
            busy.discard(fullname)
        return None

    @staticmethod
    def _wrap(spec) -> None:
        """Give `spec` a loader that stands in for its own for this one load. The loader
        is not changed, as a shared one (a builtin or frozen importer, pytest's rewriter)
        would keep the change for the life of the process."""
        if spec.loader is not None and hasattr(spec.loader, "exec_module"):
            spec.loader = _Loader(spec.loader)


class _Loader:
    """A spec's loader for one load: what it does, with the load not a traced call when
    the module is a library's, and the module's names wrapped when it has loaded."""

    def __init__(self, inner) -> None:
        self.inner = inner

    def __getattr__(self, name):
        if name == "inner":  # not set yet, as in `copy.copy`: no lookup may recurse
            raise AttributeError(name)
        return getattr(self.inner, name)

    def create_module(self, spec):
        """The inner loader's module (None: the default one)."""
        create = getattr(self.inner, "create_module", None)
        return create(spec) if create else None

    def exec_module(self, module) -> None:
        """Run the module, then put the inner loader back where the import put this one."""
        spec = getattr(module, "__spec__", None)
        quiet = not _project(getattr(spec, "origin", None) or "")
        trace = _top()
        held = trace.depth() if trace else 0
        if trace and quiet:
            trace._local.depth = held + 1
        try:
            self.inner.exec_module(module)
        finally:
            if trace:
                trace._local.depth = held
            if spec is not None and spec.loader is self:
                spec.loader = self.inner
            if getattr(module, "__loader__", None) is self:
                module.__loader__ = self.inner
        if _STACK:
            _loaded(module.__name__)


_HOOK = _Import()


# -- numba --------------------------------------------------------------------------------------


def _kernel(function):
    """A would-be jitted kernel as the plain function, recorded as one op while a trace is
    recording."""
    return _recorded(f"numba:{function.__module__}.{function.__qualname__}", function)


def no_jit() -> None:
    """Run every numba kernel as Python, each recorded as an op. Call before the project is
    imported.

    ``numba.njit`` and ``numba.jit`` are replaced, so a kernel declared after this is the
    plain function behind a recorder, whether it is written ``@njit``,
    ``@njit(cache=True, ...)`` or ``@numba.njit("f8(f8)")``. ``vectorize``, ``guvectorize``,
    ``stencil`` and ``cfunc`` are not replaced; a kernel compiled before this call is not
    recorded, and entering a `Trace` warns of any it finds.
    """
    os.environ["NUMBA_DISABLE_JIT"] = "1"
    os.environ["REDUNDANCY_NO_JIT"] = "1"
    try:
        import numba  # pylint: disable=import-outside-toplevel
    except ImportError:
        return

    def decorate(*args, **_):
        if len(args) == 1 and callable(args[0]):  # bare `@njit`
            return _kernel(args[0])
        return _kernel  # `@njit(...)`: a signature or keywords first

    numba.njit = numba.jit = decorate


def _warn_compiled() -> None:
    """Warn of numba kernels already compiled when the JIT was meant to be off."""
    dispatcher = getattr(sys.modules.get("numba.core.dispatcher"), "Dispatcher", None)
    if os.environ.get("REDUNDANCY_NO_JIT") != "1" or dispatcher is None:
        return
    held = sorted(
        f"{holder.__name__}.{name}"
        for holder in list(sys.modules.values())
        if isinstance(holder, types.ModuleType)
        for name, value in list(vars(holder).items())
        if isinstance(value, dispatcher)
    )
    if held:
        warnings.warn(
            "numba kernels compiled before no_jit() are not recorded: "
            + ", ".join(held[:8])
            + (" ..." if len(held) > 8 else ""),
            RuntimeWarning,
            stacklevel=3,
        )


if os.environ.get("REDUNDANCY_NO_JIT") == "1":
    no_jit()


def start_child() -> None:
    """Trace this interpreter, which a traced process spawned, into its own file.

    ``sitecustomize.py`` calls this when ``REDUNDANCY_CHILD_OUTPUT`` is set. The scope and tag
    are those the parent had when it spawned the interpreter, so a pool created once keeps
    them for its life.
    """
    out = os.environ["REDUNDANCY_CHILD_OUTPUT"]
    trace = Trace(output=f"{out}.child-{os.getpid()}", flush=FLUSH_CALLS)
    trace._scope = os.environ.get("REDUNDANCY_SCOPE", "-")
    trace._tag = os.environ.get("REDUNDANCY_TAG", "")
    trace.__enter__()  # pylint: disable=unnecessary-dunder-call

    # `multiprocessing` workers leave through `os._exit`, which skips `atexit`.
    def leave() -> None:
        trace.dump()
        if os.environ.get("REDUNDANCY_DEBUG"):
            lost = [
                spec
                for spec in settings()["pure"] + settings()["primitives"]
                if spec not in _WRAPPED
            ]
            if lost:
                print(
                    "pysayme.trace: never resolved in this child: " + ", ".join(lost),
                    file=sys.stderr,
                )

    multiprocessing.util.Finalize(None, leave, exitpriority=100)
    atexit.register(leave)


# -- the report -------------------------------------------------------------------------------


def _groups(calls: list[dict]) -> tuple[dict, dict]:
    """`(same, near)`: the keyable calls on input that is not all constant, by
    `(scope, op, params, inputs)` and by `(scope, op, inputs)`, in the order read."""
    same: dict = collections.defaultdict(list)
    near: dict = collections.defaultdict(list)
    for one in calls:
        inputs = tuple(one["inputs"])
        if one.get("unkeyable") or (
            inputs and all(digest.startswith("C:") for digest in inputs)
        ):
            continue
        same[(one["scope"], one["op"], one["params"], inputs)].append(one)
        if inputs:
            near[(one["scope"], one["op"], inputs)].append(one)
    return same, near


def analyse(calls: list[dict]) -> tuple[list[dict], list[dict]]:
    """`(duplicates, siblings)` of a run's calls, each ranked by the time a merge saves."""
    same, near = _groups(calls)
    duplicates = []
    for (scope, op, params, _), group in same.items():
        if len(group) > 1:
            _, *rest = sorted(group, key=lambda c: c["seconds"], reverse=True)
            duplicates.append(
                {
                    "op": op,
                    "params": params,
                    "scope": scope,
                    "calls": len(group),
                    "sites": sorted({c["site"].split("<")[0] for c in group}),
                    "paths": sorted({c["site"] for c in group})[:3],
                    "funcs": sorted({c.get("func", "?") for c in group}),
                    "processes": len({c["pid"] for c in group}),
                    "tags": sorted({c.get("tag", "") for c in group} - {""}),
                    "saving_s": sum(c["seconds"] for c in rest),
                    "bytes": group[0]["nbytes"],
                }
            )
    siblings = []
    for (scope, op, _), group in near.items():
        variants = {c["params"] for c in group}
        if len(variants) > 1:
            siblings.append(
                {
                    "op": op,
                    "scope": scope,
                    "variants": sorted(variants)[:6],
                    "count": len(variants),
                    "sites": sorted({c["site"].split("<")[0] for c in group}),
                    "seconds": sum(c["seconds"] for c in group),
                    "bytes": group[0]["nbytes"],
                }
            )
    duplicates.sort(key=lambda d: d["saving_s"], reverse=True)
    siblings.sort(key=lambda d: d["seconds"], reverse=True)
    return duplicates, siblings


def merge_scopes(rows: list[dict]) -> list[dict]:
    """Duplicates of different scopes (tests) with the same op, parameters and sites folded
    together, so a pattern seen in many runs ranks above a one-off."""
    folded: dict = {}
    for row in rows:
        key = (row["op"], row["params"], tuple(row["sites"]))
        got = folded.setdefault(
            key, {**row, "scopes": set(), "tags": set(), "saving_s": 0.0, "extra": 0}
        )
        got["scopes"].add(row["scope"])
        got["tags"].update(row["tags"])
        got["saving_s"] += row["saving_s"]
        got["extra"] += row["calls"] - 1
    return sorted(folded.values(), key=lambda d: d["saving_s"], reverse=True)


def _share(seconds: float, total: float) -> str:
    """`seconds` in milliseconds and as a share of `total`."""
    part = 100.0 * seconds / total if total > 0 else 0.0
    return f"{seconds * 1e3:.1f} ms, {part:.1f}% of traced time"


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


#: Repeated calls under `trace-min-bytes` that make a many-repeats notice.
MANY = 100
#: Rows a notice lists.
NOTICE_ROWS = 10
#: Test-driven keys the notice names.
TEST_ROWS = 5


def _order(call: dict) -> tuple:
    """What picks the original among calls, whatever order they were read in."""
    return call.get("func", "?"), call["site"]


def _path(call: dict) -> list:
    """`(pid, func, serial)` of each frame invocation `call` was made under, outermost
    first; empty where the serials are not exact."""
    stack = call.get("stack") or []
    if not call.get("exact") or not all(serial for _, _, serial in stack):
        return []
    return [(call["pid"], func, serial) for func, _, serial in stack]


def _attribute(group: list[dict]) -> list[tuple[str, dict, dict]]:
    """`(shared, repeat, original)` of every repeat in a duplicate group.

    The group's calls hang in the tree of the frame invocations they were made under. At
    each invocation, the branches below it (each invocation called beneath it, and each
    call made in it directly) did the same work: the first branch by `_order` is the
    original and each other is one repeat, keyed by that invocation's function, where
    "call once and reuse" belongs. Branches that share no invocation (in two processes,
    or without exact serials) repeat each other at the top, keyed by the innermost
    project function of the repeating call. A group of n calls has n - 1 repeats.
    """
    parent: dict = {}
    made: dict = collections.defaultdict(list)
    loose = []
    for one in group:
        path = _path(one)
        if not path:
            loose.append(one)
            continue
        for up, down in zip(path, path[1:]):
            parent.setdefault(down, up)
        made[path[-1]].append(one)
    below: dict = collections.defaultdict(list)
    for down, up in parent.items():
        below[up].append(down)
    nodes = set(parent) | set(parent.values()) | set(made)
    first: dict = {}

    def earliest(node) -> dict:
        if node not in first:
            first[node] = min(
                [*made[node], *(earliest(down) for down in below[node])], key=_order
            )
        return first[node]

    out = []
    for node in nodes:
        branches = sorted(
            [*made[node], *(earliest(down) for down in below[node])], key=_order
        )
        out += [(node[1], one, branches[0]) for one in branches[1:]]
    top = sorted([*loose, *(earliest(n) for n in nodes if n not in parent)], key=_order)
    out += [(one.get("func", "?"), one, top[0]) for one in top[1:]]
    return out


def _repeats(calls: list[dict]) -> list[dict]:
    """Every repeat of `calls` made under a project frame: its key, its shared and
    innermost functions, its op, scope, input size, time and the call paths of it and its
    original."""
    out = []
    for (scope, op, _, _), group in _groups(calls)[0].items():
        if len(group) < 2:
            continue
        for shared, one, original in _attribute(group):
            if shared == "?":
                continue
            out.append(
                {
                    "key": f"{REPEAT}{shared} -> {op}",
                    "shared": shared,
                    "inner": one.get("func", "?"),
                    "op": op,
                    "scope": scope,
                    "nbytes": one["nbytes"],
                    "seconds": one["seconds"],
                    "paths": (original["site"], one["site"]),
                }
            )
    return out


def _fold(repeats: list[dict]) -> dict:
    """`{key: row}` of `repeats` with one key folded across tests."""
    rows: dict = {}
    for one in repeats:
        row = rows.setdefault(
            one["key"],
            {
                "shared": one["shared"],
                "op": one["op"],
                "calls": 0,
                "inner": set(),
                "scopes": set(),
                "paths": set(),
                "seconds": 0.0,
            },
        )
        row["calls"] += 1
        row["inner"].add(one["inner"])
        row["scopes"].add(one["scope"])
        row["paths"].update(one["paths"])
        row["seconds"] += one["seconds"]
    return rows


def _message(key: str, row: dict, total: float) -> str:
    made = sorted(row["inner"] - {row["shared"]})
    by = f" (made in {', '.join(made[:3])})" if made else ""
    return (
        f"{row['shared']} repeats {row['op']} on identical input{by}: "
        f"{_plural(row['calls'], 'repeated call')} in "
        f"{_plural(len(row['scopes']), 'test')} ({_share(row['seconds'], total)}; "
        f"information only) via {' | '.join(sorted(row['paths'])[:3])} [{key}]"
    )


def _testing(key: str, wide) -> bool:
    """Whether a repeat's shared function is test code, by `wide` (a path predicate)."""
    path = key.removeprefix(REPEAT).rpartition(" -> ")[0].rpartition(":")[0]
    return wide is not None and wide(path)


def judge(
    calls: list[dict],
    min_bytes: int = MIN_BYTES,
    wide=None,
    tests: bool = False,
) -> tuple[dict, set, str]:
    """`({key: message}, occurred, notices)` of a traced run.

    A finding is a repeat (`_attribute`) on at least `min_bytes` of input. A repeat whose
    shared function is test code (`wide` of its path) is test-driven: left out unless
    `tests`, and counted in the notices. `occurred` is the key of every repeat, whatever
    its size, test-driven or not. A call with no project frame on its stack is a
    library's own work and is no repeat. Nothing here depends on how long a call took:
    times are in the messages and notices as information only.
    """
    total = sum(one["seconds"] for one in calls)
    repeats = _repeats(calls)
    sections = _sections(calls, NOTICE_ROWS)
    big = [one for one in repeats if one["nbytes"] >= min_bytes]
    held = [one for one in big if not tests and _testing(one["key"], wide)]
    gated = _fold([one for one in big if tests or not _testing(one["key"], wide)])
    found = {key: _message(key, row, total) for key, row in gated.items()}
    small = [
        one
        for one in repeats
        if one["nbytes"] < min_bytes and (tests or not _testing(one["key"], wide))
    ]
    parts = [
        _fallback_lines(calls),
        _test_lines(_fold(held)),
        _many_lines(_fold(small), total),
        _shared_lines(sections),
        _sibling_lines(sections),
    ]
    text = "\n\n".join("\n".join(lines) for lines in parts if lines)
    return found, {one["key"] for one in repeats}, text


def findings(
    calls: list[dict], min_bytes: int = MIN_BYTES, wide=None, tests: bool = False
) -> tuple[dict, set]:
    """`({key: message}, occurred)` of `judge`."""
    return judge(calls, min_bytes, wide, tests)[:2]


def _ranked(rows: dict) -> list:
    return sorted(rows.items(), key=lambda kv: (-kv[1]["calls"], kv[0]))


def _fallback_lines(calls: list[dict]) -> list[str]:
    if all(one.get("exact") for one in calls):
        return []
    return [
        "sys.monitoring was not available (no free tool id) for some calls: their "
        "repeats are keyed by the innermost project function, not the shared one"
    ]


def _test_lines(rows: dict) -> list[str]:
    if not rows:
        return []
    count = sum(row["calls"] for row in rows.values())
    out = [
        f"{_plural(count, 'test-driven repeat')} left out of the gate (the shared "
        "function is test code; trace-tests = true gates them), most first:"
    ]
    return out + [
        f"  {row['calls']:6d}  {key}" for key, row in _ranked(rows)[:TEST_ROWS]
    ]


def _many_lines(rows: dict, total: float) -> list[str]:
    many = [(key, row) for key, row in _ranked(rows) if row["calls"] >= MANY]
    if not many:
        return []
    out = [
        f"== many repeats: at least {MANY} repeated calls on input under "
        "trace-min-bytes (information only)"
    ]
    return out + [
        f"  {row['calls']:6d}  {key}  ({_share(row['seconds'], total)})"
        for key, row in many[:NOTICE_ROWS]
    ]


def _companions(path: str) -> list[str]:
    """The files a worker (``path.gw0``) or a spawned interpreter (``path.child-123``)
    wrote beside the trace file `path`; nothing else that shares its stem."""
    mine = re.compile(re.escape(path) + r"(\.gw\d+)?(\.child-\d+)?")
    return sorted(
        name for name in glob.glob(glob.escape(path) + ".*") if mine.fullmatch(name)
    )


def clear(path: str) -> None:
    """Remove the trace file `path` and its `_companions`, so a run does not add to the
    last."""
    for stale in [path, *_companions(path)]:
        pathlib.Path(stale).unlink(missing_ok=True)


def _written(path: str) -> list[str]:
    """The files `path` names (a pattern is allowed) and its `_companions`."""
    return sorted(set(glob.glob(path)) | set(_companions(path)))


def _lines(path: str) -> list[dict]:
    names = _written(path)
    if not names:
        raise FileNotFoundError(path)
    rows = []
    for name in names:
        with open(name, encoding="utf-8") as lines:
            rows += [json.loads(line) for line in lines if line.strip()]
    return rows


def read(path: str) -> list[dict]:
    """The calls of a trace file and of the files beside it a worker or child wrote; a
    pattern in `path` names its files."""
    return [row for row in _lines(path) if "kind" not in row]


def read_memory(path: str) -> list[dict]:
    """The ``trace-memory`` records (``kind`` ``narrow`` or ``replica``) of the files `read`
    reads."""
    return [row for row in _lines(path) if "kind" in row]


def _listed(rows: list[dict]) -> list[dict]:
    """`rows` with their sets as sorted lists, so they serialise."""
    return [
        {**row, "scopes": sorted(row["scopes"]), "tags": sorted(row["tags"])}
        for row in rows
    ]


def _sections(calls: list[dict], top: int) -> dict:
    """The report's counts and its `duplicates`, `shared` and `siblings` rows."""
    duplicates, siblings = analyse(calls)
    folded = merge_scopes(duplicates)
    seen: set = set()
    distinct = []
    for row in siblings:
        key = (row["op"], tuple(row["sites"]))
        if key not in seen:
            seen.add(key)
            distinct.append(row)
    return {
        "calls": len(calls),
        "unkeyable": sum(1 for c in calls if c.get("unkeyable")),
        "scopes": len({c["scope"] for c in calls}),
        "processes": len({c["pid"] for c in calls}),
        "traced_s": sum(c["seconds"] for c in calls),
        "repeated_s": sum(d["saving_s"] for d in duplicates),
        "duplicates": _listed(folded[:top]),
        "shared": _listed([r for r in folded if len(r["tags"]) > 1][:top]),
        "siblings": distinct[:top],
    }


def analysis(paths: list[str], top: int = 25) -> dict:
    """The report as data: counts, then `duplicates`, `shared` and `siblings` rows."""
    return _sections([one for path in paths for one in read(path)], top)


def _shared_lines(data: dict) -> list[str]:
    if not data["shared"]:
        return []
    out = ["== shared: the same work done under more than one consumer"]
    for row in data["shared"]:
        out.append(
            f"  {_share(row['saving_s'], data['traced_s'])}  "
            f"{row['op']}({row['params'][:50]})  by {', '.join(row['tags'])}"
            f"\n      via {' | '.join(row['paths'])}"
        )
    return out


def _sibling_lines(data: dict) -> list[str]:
    if not data["siblings"]:
        return []
    out = ["== siblings: same op on the same input bytes, different parameters"]
    for row in data["siblings"]:
        out.append(
            f"  {row['seconds'] * 1e3:9.2f} ms  {row['count']} variants  {row['op']}"
            f"  e.g. {row['variants'][:3]}\n      at {', '.join(row['sites'][:4])}"
        )
    return out


def notices(
    calls: list[dict], min_bytes: int = MIN_BYTES, wide=None, tests: bool = False
) -> str:
    """The notices of `judge`: information, never a failure."""
    return judge(calls, min_bytes, wide, tests)[2]


def report(paths: list[str] | str, top: int = 25) -> str:
    """The text report of the trace files at `paths`: at most `top` rows to a section."""
    data = analysis([paths] if isinstance(paths, str) else list(paths), top)
    out = [
        f"{data['calls']} traced calls ({data['unkeyable']} unkeyable), "
        f"{data['scopes']} scopes, {data['processes']} processes\n",
        f"time in traced ops {data['traced_s']:.2f}s; in duplicate repeats "
        f"{data['repeated_s']:.2f}s\n",
        "== duplicates: same op, parameters and input bytes, more than once in a run",
    ]
    for row in data["duplicates"]:
        out.append(
            f"  {_share(row['saving_s'], data['traced_s'])}  {row['extra']:5d} repeats"
            f" in {len(row['scopes']):3d} runs  {row['op']}({row['params'][:60]})"
            f"\n      via {' | '.join(row['paths'])}"
        )
    for lines in (_shared_lines(data), _sibling_lines(data)):
        out += [""] + lines if lines else []
    return "\n".join(out)


# -- the pytest plugin ------------------------------------------------------------------------

_TRACE: Trace | None = None


def _output() -> str:
    """The file this process writes: the setting, with the xdist worker named."""
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    return settings()["output"] + (f".{worker}" if worker else "")


def current() -> Trace | None:
    """The trace a pytest run is recording, if any."""
    return _TRACE


def start_run(config, output: str | None = None, fresh: bool = False) -> Trace:
    """Start the run's trace, unless one is recording: written to `output` (else
    `_output`), with `fresh` after clearing what an earlier run left."""
    global _TRACE  # pylint: disable=global-statement
    if _TRACE is None:
        if fresh:
            clear(settings()["output"])
        _TRACE = Trace(output=output or _output(), children=settings()["children"])
        _TRACE.__enter__()  # pylint: disable=unnecessary-dunder-call
        config.pluginmanager.register(_fixture_scopes(), "pysayme_trace_fixtures")
    return _TRACE


@contextlib.contextmanager
def paused():
    """Record nothing, in this process or in what it spawns, while entered: for work
    of the test tool's own, such as pysayme's static gate."""
    trace = _TRACE
    with _LOCK:
        held = trace is not None and trace in _STACK
        if held:
            _STACK.remove(trace)
    child = os.environ.pop("REDUNDANCY_CHILD_OUTPUT", None)
    try:
        yield
    finally:
        if child is not None:
            os.environ["REDUNDANCY_CHILD_OUTPUT"] = child
        with _LOCK:
            if held:
                _STACK.append(trace)


def pytest_configure(config) -> None:
    """Start tracing before any test module is imported. The controller clears what an
    earlier run left, so a second run does not double every call."""
    start_run(config, fresh="PYTEST_XDIST_WORKER" not in os.environ)


def _fixture_scopes():
    """The hook that gives a module- or session-scoped fixture a scope of its own. Built
    here so that importing this module, in a spawned worker or for the `Trace` API, does
    not import pytest."""
    import pytest  # pylint: disable=import-outside-toplevel

    class FixtureScopes:  # pylint: disable=too-few-public-methods
        """Fixtures set up for the first test that needs them are not that test's work."""

        @staticmethod
        @pytest.hookimpl(wrapper=True)
        def pytest_fixture_setup(fixturedef, request):
            """Trace a fixture of a wider scope than a test as its own scope."""
            trace = _TRACE
            if trace is None or fixturedef.scope == "function":
                return (yield)
            before = trace.scope
            trace.scope = f"fixture:{fixturedef.argname}"
            try:
                return (yield)
            finally:
                trace.scope = before

    return FixtureScopes()


def pytest_collectstart(collector) -> None:
    """Work done while a module is imported or parametrised has a scope of its own, so it is
    not one pseudo-run with every other import."""
    if _TRACE is not None:
        _TRACE.scope = f"collect:{collector.nodeid}"


def pytest_collection_finish(session) -> None:
    """Wrap the names the collected modules hold, and refuse a setting that names nothing."""
    if _TRACE is not None:
        missing = _TRACE.patch_all()
        if missing:
            import pytest  # pylint: disable=import-outside-toplevel

            pytest.exit(
                "[tool.pysayme] trace-pure and trace-primitives names that do not "
                "resolve to a function: " + ", ".join(missing),
                returncode=4,
            )


def pytest_runtest_setup(item) -> None:
    """A test is a scope."""
    if _TRACE is not None:
        _TRACE.scope = item.nodeid


def pytest_runtest_teardown(item) -> None:
    """Keep what the test traced."""
    if _TRACE is not None:
        _TRACE.dump()


def pytest_sessionfinish(session) -> None:
    """Write everything traced. Under xdist a worker reports itself finished after this
    hook, so the controller reads a worker's file only once it is complete."""
    if _TRACE is not None:
        _TRACE.dump()


def pytest_unconfigure(config) -> None:
    """Stop tracing and restore every name."""
    global _TRACE  # pylint: disable=global-statement
    if _TRACE is not None:
        _TRACE.dump()
        _TRACE.__exit__()
        _TRACE = None


def main(argv=None) -> int:
    """``report TRACE [TRACE ...] [--top N] [--json]``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["report"])
    parser.add_argument(
        "trace", nargs="+", help="trace files; ``F.*`` beside each are read too"
    )
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--json", action="store_true", help="the analysed rows as JSON")
    args = parser.parse_args(argv)
    if args.json:
        print(json.dumps(analysis(args.trace, args.top), indent=2))
    else:
        print(report(args.trace, args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
