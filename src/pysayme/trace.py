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
and elapsed duration. An argument's key is its name and value: a scalar by value, an array
by a digest of its dtype, shape and bytes, a list, tuple, dict or dataclass by what it
holds. An argument
that cannot be keyed (an object with no value to read, a device tensor, an object array)
makes the whole call ``unkeyable``: it is left out of repeats, so it can neither
hide a repeat nor invent one. Arguments are keyed before the call, so a function that
overwrites its input is keyed by what it was given, and a call is keyed by signature, so
``fft(x, 8)`` and ``fft(x, n=8)`` are one op.

A run is the unit (one test, or one ``with Trace()`` block). The report covers:

- duplicates: the same op, parameters and input bytes more than once in a run, ranked by
  the time of every call after the first. Merge them by calling once, or cache.
- shared: duplicates made under more than one ``Trace.tag`` (a consumer such as a sensor
  or a pass), so work that several consumers repeat shows as one finding.
- siblings: the same op on the same input bytes under different parameters (a signal
  transformed at two sizes). They cannot merge as they stand, but one lower-level product
  may feed both.
- untraced: time in public NumPy and SciPy functions called directly from project code
  without an operation wrapper.

A constant array (zeros, a DC level) repeats by coincidence and is left out. A traced call
made inside a keyable traced call is the outer call's work. Traces nest, and threads are traced
independently.

Settings: the ``trace-*`` keys of ``[tool.pysayme]`` in ``pyproject.toml``, each overridden
by the environment variable ``PYSAYME_TRACE_<KEY>`` (``trace-pure``: ``PYSAYME_TRACE_PURE``).
See ``docs/efficiency/trace.md``.

| key | meaning |
|---|---|
| ``trace-pure`` | ``module:function`` to record: pure in their arguments |
| ``trace-primitives`` | more ``module:function`` to record |
| ``trace-forwarders`` | files that only forward to a primitive |
| ``trace-ignore`` | more argument names left out of every key |
| ``trace-output`` | the trace file a pytest run writes |
| ``trace-children`` | trace spawned interpreters too (default true) |
| ``trace-memory`` | run the arrays backend beside the trace (facts only) |

``PYSAYME_TRACE_NO_JIT=1``, or ``no_jit()`` before the project is imported, runs numba
kernels as Python and records each as one op. Kernels then run at interpreter speed, so counts are
meaningful in that mode and times are not.

Arrays are digested in full, so a trace is opt-in. This
module imports numpy and not pytest, as every interpreter a traced run spawns imports it.
"""

# The recorder reads a trace's per-thread depth, and the pytest hooks take the arguments
# pytest passes whether or not they are used.
# pylint: disable=protected-access,unused-argument,too-many-lines

from __future__ import annotations

import abc
import argparse
import atexit
import collections
import concurrent.futures
import contextlib
import dataclasses
import datetime
import decimal
import enum
import fnmatch
import fractions
import functools
import glob
import hashlib
import importlib
import importlib.abc
import inspect
import itertools
import json
import logging
import multiprocessing.util
import os
import pathlib
import sys
import sysconfig
import threading
import time
import tomllib
import types
import typing
import warnings
from dataclasses import dataclass, field

import numpy as np

_FFT = {
    f"{package}.fft:{name}": name
    for package in ("numpy", "scipy")
    for name in (
        "fft",
        "ifft",
        "rfft",
        "irfft",
        "fftn",
        "ifftn",
        "rfftn",
        "irfftn",
        "fft2",
        "ifft2",
        "rfft2",
        "irfft2",
        "hfft",
        "ihfft",
    )
}
_FILTERS = (
    "correlate1d",
    "convolve1d",
    "gaussian_filter1d",
    "gaussian_filter",
    "prewitt",
    "sobel",
    "generic_laplace",
    "laplace",
    "gaussian_laplace",
    "generic_gradient_magnitude",
    "gaussian_gradient_magnitude",
    "correlate",
    "convolve",
    "uniform_filter1d",
    "uniform_filter",
    "minimum_filter1d",
    "maximum_filter1d",
    "minimum_filter",
    "maximum_filter",
    "rank_filter",
    "median_filter",
    "percentile_filter",
    "generic_filter1d",
    "generic_filter",
    "vectorized_filter",
    "spline_filter",
    "spline_filter1d",
)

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
    "numpy.linalg:lstsq",
    "numpy.linalg:solve",
    "numpy.linalg:norm",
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
    *_FFT,
    *(f"scipy.ndimage:{name}" for name in _FILTERS),
)
#: The trace file a pytest run writes, relative to the pyproject's directory.
OUTPUT = ".pysayme/trace.jsonl"
#: The prefix of the variables that set the tracer: ``<ENV><KEY>`` overrides ``trace-<key>``.
ENV = "PYSAYME_TRACE_"
#: Run numba kernels as Python (`no_jit`); say why a child is not traced.
NO_JIT, DEBUG = ENV + "NO_JIT", ENV + "DEBUG"
#: What a traced process hands the interpreters it spawns (`export`): the file each child
#: traces into, the settings' base directory, the test running and the trace's tag.
CHILD_OUTPUT, CHILD_BASE, CHILD_SCOPE, CHILD_TAG = (
    ENV + "CHILD_OUTPUT",
    ENV + "BASE",
    ENV + "SCOPE",
    ENV + "TAG",
)
#: The fewest input bytes a repeat must have to be a gate finding.
MIN_BYTES = 4096
#: The prefix of a repeat's allowlist key.
REPEAT = "repeat:"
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
    datetime.date,
    datetime.time,
    datetime.timedelta,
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
#: The serial of each invocation of a project function: its ``id(frame)`` on each thread.
_INVOKED = threading.local()
_SERIALS = itertools.count(1)
#: Python library functions with local return events for direct project calls.
_TIMED: set = set()
_NATIVE = {id(kind) for kind in (types.BuiltinFunctionType, np.ufunc, type(np.sum))}


def use(pyproject) -> None:
    """Read the settings from `pyproject` (else ``pyproject.toml`` in the working
    directory) from now on."""
    _SOURCE["pyproject"] = str(pyproject)
    settings.cache_clear()
    project_scope.cache_clear()


#: The variables a process's children take `project_scope` from: roots and exclude globs, each
#: joined by ``os.pathsep``.
ROOTS, EXCLUDE = "PYSAYME_ROOTS", "PYSAYME_EXCLUDE"


def _table(pyproject: str) -> dict:
    """``[tool.pysayme]`` of the file `pyproject`; empty where there is none."""
    if not os.path.isfile(pyproject):
        return {}
    with open(pyproject, "rb") as handle:
        return tomllib.load(handle).get("tool", {}).get("pysayme", {})


@functools.cache
def project_scope() -> tuple[tuple, tuple]:
    """``(roots, exclude)`` of ``[tool.pysayme]``, as ``pysayme check`` reads them: the
    project paths (``["."]`` by default) and the globs left out (a list, or a table's
    keys), relative to the pyproject's directory. `ROOTS` and `EXCLUDE` override them.
    """
    table = _table(_SOURCE["pyproject"])
    roots = os.environ.get(ROOTS)
    exclude = os.environ.get(EXCLUDE)
    found = roots.split(os.pathsep) if roots is not None else table.get("roots", ["."])
    left = (
        exclude.split(os.pathsep) if exclude is not None else table.get("exclude", [])
    )
    base = settings()["base"]
    cleaned = tuple(
        "" if root == "." else root
        for root in (relative(os.path.join(base, one), base) for one in found)
    )
    return cleaned, tuple(one for one in left if one)


def in_scope(rel: str) -> bool:
    """Whether a file at `rel` (relative to the settings' base, `relative`) is the
    project's for the facts backends: under a root or test code inside the
    base, and matched by no exclude glob."""
    roots, exclude = project_scope()
    if any(fnmatch.fnmatch(rel, pattern) for pattern in exclude):
        return False
    if not rel.startswith("../") and rel != ".." and testing(rel):
        return True
    base = settings()["base"]
    path = pathlib.Path(os.path.normpath(os.path.join(base, rel)))
    return any(
        path.is_relative_to(os.path.normpath(os.path.join(base, root)))
        for root in roots
    )


@functools.cache
def settings() -> dict:
    """The settings: the ``trace-*`` keys of ``[tool.pysayme]``, then the environment.

    ``base`` is the directory a call's function is named relative to: the pyproject's.
    ``output`` is absolute.
    """
    pyproject = _SOURCE["pyproject"]
    # A traced child takes its settings from the parent's environment, not from whatever
    # project its working directory happens to be in.
    child = CHILD_OUTPUT in os.environ
    table = {} if child else _table(pyproject)
    base = (os.environ.get(CHILD_BASE) if child else None) or os.path.dirname(
        os.path.abspath(pyproject)
    )

    def listed(key: str) -> tuple:
        text = os.environ.get(ENV + key.upper())
        found = text.split(",") if text is not None else table.get(f"trace-{key}", [])
        return tuple(one for one in found if one)

    children = os.environ.get(ENV + "CHILDREN")
    memory = os.environ.get(ENV + "MEMORY")
    output = os.environ.get(ENV + "OUTPUT") or os.path.join(
        base, table.get("trace-output", OUTPUT)
    )
    return {
        "pure": listed("pure"),
        "primitives": listed("primitives"),
        "forwarders": listed("forwarders"),
        "ignore": listed("ignore"),
        "output": os.path.abspath(output),
        "children": (
            table.get("trace-children", True) if children is None else children != "0"
        ),
        "memory": table.get("trace-memory", False) if memory is None else memory != "0",
        "base": base,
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
    arguments: tuple = ()
    fft_dtype: str = ""
    result_bytes: int | None = None
    unkeyable_argument: str = ""


# -- keying ---------------------------------------------------------------------------------


# Read NumPy storage without calling a subclass's attribute hooks.
_ARRAY_BASE = vars(np.ndarray)["base"].__get__
_ARRAY_BYTES = vars(np.ndarray)["nbytes"].__get__


def _result_bytes(result) -> int | None:
    """Distinct backing buffers held by a result, without keeping the objects alive."""
    pending = [result]
    seen = set()
    size = 0
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        kind = type(value)
        if issubclass(kind, np.ndarray):
            base = _ARRAY_BASE(value)
            if base is None:
                size += _ARRAY_BYTES(value)
            else:
                pending.append(base)
        elif kind is memoryview:
            with contextlib.suppress(ValueError):
                pending.append(value.obj)
        elif kind is bytes or kind is bytearray:
            size += len(value)
        elif issubclass(kind, tuple):
            pending.extend(tuple.__iter__(value))
        elif kind is list:
            pending.extend(value)
        elif kind is dict:
            pending.extend(value.values())
    return size or None


class _Unkeyable(Exception):
    """An argument has no value the key can state."""

    def __init__(self, path, value):
        kind = type(value)
        super().__init__(f"{path} ({kind.__module__}.{kind.__name__})")


def _constant(flat: np.ndarray) -> bool:
    """Whether every element of a flat array equals its first, a block at a time."""
    for at in range(0, flat.size, BLOCK):
        if not (flat[at : at + BLOCK] == flat[0]).all():
            return False
    return True


def _digest(value: np.ndarray) -> str:
    """A content digest of an array: dtype, shape and bytes, ``C:`` first if it is constant."""
    if isinstance(value, np.ma.MaskedArray):
        mask = value.mask
        state = (
            _digest(value.data),
            None if mask is np.ma.nomask else _digest(mask),
            _digest(np.asarray(value.view().fill_value)),
            value.hardmask,
        )
        constant = state[0].startswith("C:") and (
            state[1] is None or state[1].startswith("C:")
        )
        digest = hashlib.blake2b(repr(state).encode(), digest_size=12)
        return ("C:" if constant else "") + digest.hexdigest()
    held = np.ascontiguousarray(value)
    flat = held.reshape(-1)
    constant = flat.size > 1 and _constant(flat)
    digest = hashlib.blake2b(digest_size=12)
    digest.update(repr((value.dtype.descr, value.shape)).encode())
    digest.update(flat.view(np.uint8))
    return ("C:" if constant else "") + digest.hexdigest()


def _pandas_values(column, path, pd):
    """Digest typed values without coercing heterogeneous columns together."""
    dtype = column.dtype
    if not isinstance(dtype, (np.dtype, pd.StringDtype)):
        raise _Unkeyable(path, column)
    values = column.to_numpy(copy=False)
    if not values.dtype.hasobject:
        return _digest(values)
    digest = hashlib.blake2b(repr(dtype).encode(), digest_size=12)
    for item in values:
        if (
            item is not None
            and item is not pd.NA
            and type(item) not in (str, bytes, bool, int, float, complex)
        ):
            raise _Unkeyable(path, item)
        token = repr(item).encode()
        digest.update(len(token).to_bytes(8, "little"))
        digest.update(token)
    return digest.hexdigest()


def _pandas_digest(value, path, pd):
    """Include axes and names in a single opaque argument digest."""

    def axis(index):
        index_type = type(index)
        if index_type is pd.RangeIndex:
            return (index.start, index.stop, index.step, label(index.name))
        if index_type is not pd.Index:
            raise _Unkeyable(path, index)
        return (_pandas_values(index, path, pd), label(index.name))

    def label(name):
        if name is not None and type(name) not in (
            str,
            bytes,
            bool,
            int,
            float,
            complex,
        ):
            raise _Unkeyable(path, name)
        return name

    kind = type(value)
    if kind in (pd.DataFrame, pd.Series) and value.attrs:
        raise _Unkeyable(path, value)
    if kind is pd.DataFrame:
        columns = tuple(_pandas_values(col, path, pd) for _, col in value.items())
        key = (axis(value.index), axis(value.columns), columns)
        size = sum(value.memory_usage(index=False))
    elif kind is pd.Series:
        key = (axis(value.index), label(value.name), _pandas_values(value, path, pd))
        size = value.nbytes
    else:
        key = axis(value)
        size = value.nbytes
    digest = hashlib.blake2b(repr((kind.__name__, key)).encode(), digest_size=12)
    return digest.hexdigest(), int(size)


def _text(value) -> str:
    """Never persist string or byte contents, including short values."""
    if isinstance(value, str):
        data = b"s" + str.encode(value, "utf8", "surrogatepass")
    elif isinstance(value, bytes):
        data = b"b" + value
    else:
        text = repr(value)
        if len(text) < SCALAR and isinstance(
            value, (int, float, complex, type(None), np.number)
        ):
            return text
        data = text.encode("utf8", "surrogatepass")
    return "#" + hashlib.blake2b(data, digest_size=16).hexdigest()


def _array(value, path: str, scalars: list, arrays: list) -> int:
    """Key an array-like; its bytes bring `value` to a number of bytes."""
    pd = sys.modules.get("pandas")
    kind = type(value)
    if (
        pd is not None
        and not isinstance(value, np.ndarray)
        and isinstance(value, (pd.Series, pd.DataFrame, pd.Index))
    ):
        digest, size = _pandas_digest(value, path, pd)
        arrays.append(digest)
        return size
    if isinstance(value, np.ma.MaskedArray) and kind is not np.ma.MaskedArray:
        raise _Unkeyable(path, value)
    if not isinstance(value, np.ndarray):
        try:
            value = np.asarray(value)
        except Exception as bad:  # pylint: disable=broad-exception-caught
            raise _Unkeyable(path, value) from bad
    if value.dtype.hasobject:
        raise _Unkeyable(path, value)
    arrays.append(_digest(value))
    return value.nbytes


_DISPATCHER = type(np.sum)


def _numpy_callable(value) -> str | None:
    """Name an exported NumPy callable, verifying identity before ignoring state."""
    kind = type(value)
    if kind is types.BuiltinMethodType and isinstance(value.__self__, np.ufunc):
        owner = _numpy_callable(value.__self__)
        return f"{owner}.{value.__name__}" if owner else None
    if kind is not np.ufunc and kind is not _DISPATCHER:
        return None
    module = getattr(value, "__module__", "numpy")
    if not isinstance(module, str) or module.partition(".")[0] != "numpy":
        return None
    namespace = sys.modules.get(module)
    name = value.__name__
    if namespace is None or vars(namespace).get(name) is not value:
        return None
    return f"{module}.{name}"


def _callable_members(value):
    """State bound to a function before invocation."""
    if isinstance(value, functools.partial):
        return [
            (".func", value.func),
            (".args", value.args),
            (".keywords", value.keywords),
        ]
    if isinstance(value, types.MethodType):
        return [(".__func__", value.__func__), (".__self__", value.__self__)]
    if (
        isinstance(value, types.BuiltinMethodType)
        and value.__self__ is not None
        and not isinstance(value.__self__, types.ModuleType)
    ):
        return [(".__name__", value.__name__), (".__self__", value.__self__)]
    return None


def _members(value) -> list[tuple[str, object]] | None:
    """The `(path suffix, member)` pairs of a container, None for anything else."""
    if isinstance(value, tuple):
        return [(f"[{at}]", one) for at, one in enumerate(tuple.__iter__(value))]
    if isinstance(value, list):
        return [(f"[{at}]", one) for at, one in enumerate(list.__iter__(value))]
    if callable(value):
        held = _callable_members(value)
        if held is not None:
            return held
    if origin := typing.get_origin(value):
        return [(".origin", origin), (".args", typing.get_args(value))]
    return None


def _instance(value, path, scalars, arrays, depth):
    """Key project instance storage, including inherited slots."""
    kind = type(value)
    for base in kind.__mro__[:-1]:
        if base is not kind and base in (abc.ABC, typing.Generic, typing.Protocol):
            continue
        source = getattr(sys.modules.get(base.__module__), "__file__", None)
        if (
            not source
            or not project_file(source)
            or not in_scope(relative(source, settings()["base"]))
        ):
            raise _Unkeyable(path, value)
    if kind is object:
        raise _Unkeyable(path, value)
    return _state(value, path, scalars, arrays, depth)


def _state(value, path, scalars, arrays, depth):
    """Include storage outside a container payload or declared dataclass fields."""
    kind = type(value)
    state = object.__getstate__(value)
    scalars.append(f"{path}:{kind.__module__}.{kind.__qualname__}")
    size = 0
    for storage in state if isinstance(state, tuple) else (state,):
        if storage and any(not isinstance(name, str) for name in storage):
            raise _Unkeyable(path, value)
        names = list(storage or ())
        scalars.append(f"{path}={names!r}")
        for name in names:
            size += _walk(storage[name], f"{path}.{name}", scalars, arrays, depth + 1)
    return size


def _unordered(value, path, scalars, arrays, depth):
    """Order set elements by their complete keys, including array digests."""
    keys = []
    size = 0
    base = set if isinstance(value, set) else frozenset
    for item in base.__iter__(value):
        params, inputs = [], []
        size += _walk(item, path + "[]", params, inputs, depth + 1)
        keys.append((params, inputs))
    scalars.append(f"{path}:{type(value).__name__}{len(keys)}")
    for params, inputs in sorted(keys):
        scalars.append(repr((params, len(inputs))))
        arrays.extend(inputs)
    return size


_DEFAULT_FACTORY = collections.defaultdict.default_factory.__get__


def _mapping(value, path, scalars, arrays, depth):
    """Visit only known in-memory storage, keeping layers and insertion order."""
    kind = type(value)
    if kind in (collections.UserDict, collections.ChainMap):
        return _state(value, path, scalars, arrays, depth)
    if not isinstance(value, dict):
        raise _Unkeyable(path, value)
    size = 0
    if kind is not dict:
        size += _state(value, path, scalars, arrays, depth)
    if isinstance(value, collections.defaultdict):
        factory = _DEFAULT_FACTORY(value)
        size += _walk(factory, path + ".default_factory", scalars, arrays, depth + 1)
    base = (
        collections.OrderedDict if isinstance(value, collections.OrderedDict) else dict
    )
    scalars.append(f"{path}:dict{dict.__len__(value)}")
    for i, (key, item) in enumerate(base.items(value)):
        size += _walk(key, f"{path}.key[{i}]", scalars, arrays, depth + 1)
        size += _walk(item, f"{path}[{i}]", scalars, arrays, depth + 1)
    return size


def _walk(value, path, scalars, arrays, depth=0):
    """Preserve the failing path and type without formatting exception text."""
    try:
        return _visit(value, path, scalars, arrays, depth)
    except _Unkeyable:
        raise
    except Exception as bad:  # pylint: disable=broad-exception-caught
        raise _Unkeyable(path, value) from bad


def _visit(value, path: str, scalars: list, arrays: list, depth: int = 0) -> int:
    """Key `value` into `scalars` and `arrays`; the bytes of the arrays it holds."""
    if depth > NESTING:
        raise _Unkeyable(path, value)
    if isinstance(value, collections.abc.Mapping):
        return _mapping(value, path, scalars, arrays, depth)
    if label := _numpy_callable(value):
        scalars.append(f"{path}={label}")
        return 0
    if isinstance(value, (list, tuple, set, frozenset)):
        size = 0
        if type(value) not in (list, tuple, set, frozenset):
            size = _state(value, path, scalars, arrays, depth)
        if isinstance(value, (set, frozenset)):
            return size + _unordered(value, path, scalars, arrays, depth)
        return size + _other(value, path, scalars, arrays, depth)
    return _other(value, path, scalars, arrays, depth)


def _other(value, path, scalars, arrays, depth):
    if value is None or isinstance(
        value, (bool, int, float, complex, str, bytes, np.generic)
    ):
        scalars.append(f"{path}={_text(value)}")
    elif (members := _members(value)) is not None:
        scalars.append(f"{path}:{type(value).__name__}{len(members)}")
        return sum(
            _walk(one, path + at, scalars, arrays, depth + 1) for at, one in members
        )
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _state(value, path, scalars, arrays, depth)
    elif isinstance(value, np.ndarray) or hasattr(value, "__array__"):
        return _array(value, path, scalars, arrays)
    elif isinstance(value, logging.Logger):
        scalars.append(f"{path}:logger={_text(value.name)}")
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
        return _instance(value, path, scalars, arrays, depth)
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
        raise _Unkeyable(path, cell) from empty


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


def _fft_binder(bind):
    """Use common parameter names for NumPy and SciPy transforms."""

    def normalized(args, kwargs):
        bound = bind(args, kwargs)
        if bound is None:
            return None
        if bound.get("plan") is None:
            bound.pop("plan", None)
        if bound.get("norm") == "backward":
            bound["norm"] = None
        return {("a" if name == "x" else name): value for name, value in bound.items()}

    return normalized


def _named(bind, args: tuple, kwargs: dict) -> list[tuple[str, object]]:
    """`(name, value)` of each argument: bound to the signature, else by position then name."""
    bound = bind(args, kwargs) if bind is not None else None
    if bound is not None:
        return list(bound.items())
    return [(f"#{at}", one) for at, one in enumerate(args)] + sorted(kwargs.items())


def _key(bind, args: tuple, kwargs: dict) -> tuple[str, tuple, int, str, tuple]:
    """`(params, inputs, nbytes, unkeyable argument, arguments)` of a call, read before it runs.

    An ``out`` argument is where the result goes, and ``overwrite_*``, ``workers`` and
    ``check_finite`` are how it is computed, not what from, so none is part of the key
    (the ``ignore`` setting adds more).
    """
    left = IGNORED + settings()["ignore"]
    arguments = []
    scalars: list = []
    arrays: list = []
    size = 0
    name = "?"
    try:
        for name, value in _named(bind, args, kwargs):
            if name not in left and not name.startswith("overwrite_"):
                start = len(scalars)
                size += _walk(value, name, scalars, arrays)
                arguments.append((name, tuple(scalars[start:])))
    except _Unkeyable as failure:
        return "", (), 0, str(failure), ()
    except Exception:  # pylint: disable=broad-exception-caught
        return "", (), 0, name, ()
    return ",".join(scalars), tuple(arrays), size, "", tuple(arguments)


# -- the trace --------------------------------------------------------------------------------


def project_file(name: str) -> bool:
    """Whether a frame's file is project code: not pysayme, the standard library or an
    installed package."""
    path = os.path.normpath(name)
    return (
        os.path.isabs(name)
        and not path.startswith(_HERE + os.sep)
        and not path.startswith(_LIBRARY)
    )


#: The methods Python runs on an attribute access, not on a call: a project's own
#: ``__getattribute__``, ``__getattr__``, ``__setattr__``, ``__delattr__`` and a descriptor's
#: ``__get__``, ``__set__``, ``__delete__``.
ACCESSORS = frozenset(
    ("__getattribute__", "__getattr__", "__setattr__", "__delattr__", "__get__",
     "__set__", "__delete__")
)  # fmt: skip


def accessor(code) -> bool:
    """Whether `code` is an attribute accessor (`ACCESSORS`). The facts backends leave
    them unwatched: one runs on every attribute access, which no project call makes, and
    what a getter returns is held already, not made."""
    return code.co_name in ACCESSORS


# -- sys.monitoring tool ids and refcounts, shared by every watcher --------------------------
#
# pysayme's watchers (this trace, the peak survey and focus, the other facts backends) take
# ``sys.monitoring`` tool ids here and give them back here, so any of them run together in
# one process: each gets its own id, or None when none is free. It lives in this module
# because a traced child interpreter loads this file alone (``_child/sitecustomize.py``).

#: Tool ids taken, in order: those CPython assigns to no one, then the profiler's and the
#: optimizer's. The debugger's (0) and coverage's (1) are never taken, so a watched run
#: leaves pdb and coverage free to register.
TOOL_IDS = (3, 4, 2, 5)
#: The tool ids pysayme holds: ``id -> name``.
TOOLS: dict[int, str] = {}
_TOOLS_LOCK = threading.Lock()


def _tool_events() -> tuple:
    events = sys.monitoring.events
    return (
        events.PY_START, events.PY_RESUME, events.PY_RETURN, events.PY_YIELD,
        events.PY_UNWIND, events.CALL, events.C_RETURN, events.C_RAISE,
    )  # fmt: skip


def claim_tool(name: str) -> int | None:
    """A free tool id, taken under `name`; None when every id in `TOOL_IDS` is in use, by
    pysayme or anyone else."""
    with _TOOLS_LOCK:
        for tool in TOOL_IDS:
            if tool in TOOLS:
                continue
            try:
                sys.monitoring.use_tool_id(tool, name)
            except ValueError:
                continue
            TOOLS[tool] = name
            return tool
    return None


def release_tool(tool: int | None) -> None:
    """Turn off `tool`'s events, drop its callbacks and free it. Nothing for None or for an
    id pysayme does not hold."""
    with _TOOLS_LOCK:
        if tool is None or tool not in TOOLS:
            return
        del TOOLS[tool]
        monitoring = sys.monitoring
        monitoring.set_events(tool, 0)
        for event in _tool_events():
            monitoring.register_callback(tool, event, None)
        monitoring.free_tool_id(tool)


def watch(name: str, callbacks: dict, on: bool = True) -> int | None:
    """A tool id claimed under `name` with `callbacks` (``event -> callable``) registered
    and, with `on`, their events on (else ``sys.monitoring.set_events`` turns them on
    later); None when no id is free. `release_tool` undoes it."""
    tool = claim_tool(name)
    if tool is None:
        return None
    monitoring = sys.monitoring
    events = 0
    for event, callback in callbacks.items():
        monitoring.register_callback(tool, event, callback)
        events |= event
    monitoring.set_events(tool, events if on else 0)
    # Code a disabled event left silent under an earlier watch reports again.
    monitoring.restart_events()
    return tool


class Tool:  # pylint: disable=too-few-public-methods
    """A watcher that holds one tool id (`tool`, from `watch`); `stop` gives it back."""

    tool: int | None = None

    def stop(self) -> None:
        release_tool(self.tool)
        self.tool = None


def sole_counts() -> tuple[int, int]:
    """The reference counts a reader of a frame's ``f_locals`` sees for an array only that
    frame holds, and for a buffer held by that view. Probe with the same loop as
    the readers because frame caching and borrowed references vary by interpreter.
    """

    def probe():
        held = np.empty(4)[1:]
        counts = (0, 0)
        for _, one in list(sys._getframe().f_locals.items()):
            if one is held:
                base = one.base
                counts = (sys.getrefcount(one), sys.getrefcount(base))
                del base
                break
        return counts

    return probe()


#: `sole_counts`, measured once at import.
SOLE, SOLE_BASE = sole_counts()


#: The references passing an object to `holders` adds: measured just below.
PASSING = 0


def holders(value) -> int:
    """How many references hold `value`, less those passing it here made. Pass the result
    of an expression (an attribute, an item). Avoid a bare local
    name, which 3.14 may lend without a reference."""
    return sys.getrefcount(value) - PASSING


def _passing() -> int:
    box = [object()]
    return holders(box[0]) - 1  # less the list's


PASSING = _passing()


# -- invocations -----------------------------------------------------------------------------


def _invocations() -> dict:
    """This thread's ``id(frame) -> serial`` of the project frames that started."""
    held = getattr(_INVOKED, "frames", None)
    if held is None:
        held = _INVOKED.frames = {}
    return held


_monitored_file = functools.cache(project_file)


def _started(code, _offset):
    """``PY_START``: a project function's new invocation takes a new serial, so a frame
    address reused after a frame exits names a new invocation. A library's code stops
    reporting after its first start."""
    try:
        if not _monitored_file(code.co_filename):
            return sys.monitoring.DISABLE
        _invocations()[id(sys._getframe(1))] = next(_SERIALS)
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    return None


def _library_call(code, _offset, function, _arg):
    """Time direct calls to unwrapped library and project functions."""
    if not _monitored_file(code.co_filename):
        return sys.monitoring.DISABLE
    trace = _top()
    if trace is None or trace.depth():
        return None
    spec = _library_spec(function) or _project_spec(function)
    if spec:
        op, target, project = spec
        _timings(trace)[id(sys._getframe(1))] = target, op, project, time.perf_counter()
    return None


@functools.cache
def _project_source(path):
    if not _monitored_file(path):
        return False
    rel = relative(path, settings()["base"])
    return not testing(rel) and in_scope(rel)


def _project_spec(function):
    """Only suggest project functions reachable by a trace-pure name."""
    kind = type(function)
    if kind is types.MethodType:
        function = function.__func__
        kind = type(function)
    if kind is not types.FunctionType:
        return None
    module = function.__module__
    name = function.__qualname__
    if (
        not isinstance(module, str)
        or module == "__main__"
        or module not in sys.modules
        or "<" in name
        or not _project_source(function.__code__.co_filename)
    ):
        return None
    return _python_spec(function, f"{module}:{name}", True)


def _library_spec(function):
    """The operator and matching return event target for a direct library call."""
    kind = type(function)
    if kind is not types.FunctionType and id(kind) not in _NATIVE:
        return None
    module = getattr(function, "__module__", "numpy")
    if not isinstance(module, str) or module.partition(".")[0] not in (
        "numpy",
        "scipy",
    ):
        return None
    name = function.__name__
    if name.startswith("_"):
        return None
    op = f"{module.partition('._')[0]}:{name}"
    if kind is not types.FunctionType:
        return op, function, False
    return _python_spec(function, op, False)


def _python_spec(function, op, project):
    if (
        "__pysayme_wrapped__" in function.__dict__
        or inspect.isgeneratorfunction(function)
        or inspect.iscoroutinefunction(function)
        or inspect.isasyncgenfunction(function)
    ):
        return None
    target = function.__code__
    if target not in _TIMED:
        sys.monitoring.set_local_events(
            _MONITOR["tool"], target, sys.monitoring.events.PY_RETURN
        )
        _TIMED.add(target)
    return op, target, project


def _timings(trace):
    pending = getattr(trace._local, "pending", None)
    if pending is None:
        pending = trace._local.pending = {}
    return pending


def _elapsed(caller, target):
    trace = _top()
    if trace is None:
        return
    pending = _timings(trace)
    entry = pending.get(id(caller))
    if entry and entry[0] is target:
        _, op, project, began = pending.pop(id(caller))
        seconds = time.perf_counter() - began
        with trace._lock:
            costs = trace.projects if project else trace.untraced
            row = costs.setdefault(op, [0, 0.0])
            row[0] += 1
            row[1] += seconds


def _native_end(_code, _offset, function, _arg):
    _elapsed(sys._getframe(1), function)


def _python_end(code, _offset, _value):
    if code in _TIMED:
        _elapsed(sys._getframe(1).f_back, code)


def _monitor() -> bool:
    """Number invocations from now on; whether a ``sys.monitoring`` tool id was free."""
    global _INVOKED  # pylint: disable=global-statement
    if _MONITOR["tool"] is not None:
        return True
    _INVOKED = threading.local()
    _monitored_file.cache_clear()
    _project_source.cache_clear()
    # Never the debugger's or coverage's id (`TOOL_IDS`).
    events = sys.monitoring.events
    tool = watch(
        "pysayme.trace",
        {
            events.PY_START: _started,
            events.CALL: _library_call,
            events.C_RETURN: _native_end,
            events.C_RAISE: _native_end,
            events.PY_UNWIND: _python_end,
        },
        on=False,
    )
    if tool is None:
        return False
    _MONITOR["tool"] = tool
    sys.monitoring.register_callback(tool, events.PY_RETURN, _python_end)
    sys.monitoring.set_events(
        tool,
        events.PY_START
        | events.CALL
        | events.C_RETURN
        | events.C_RAISE
        | events.PY_UNWIND,
    )
    return True


def _unmonitor() -> None:
    """Stop numbering invocations and free the tool id."""
    if _MONITOR["tool"] is not None:
        sys.monitoring.set_events(_MONITOR["tool"], 0)
    for code in _TIMED:
        sys.monitoring.set_local_events(_MONITOR["tool"], code, 0)
    _TIMED.clear()
    release_tool(_MONITOR["tool"])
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
def relative(name: str, base: str) -> str:
    """A file's path relative to `base`, with forward slashes."""
    return pathlib.Path(os.path.relpath(name, base)).as_posix()


_TESTING = ("tests", "test", "testing")


def testing(rel: str) -> bool:
    """Whether a project-relative path is test code: under a tests directory, a
    ``test_*.py`` or ``*_test.py`` module, or a ``conftest.py``."""
    parts = pathlib.PurePosixPath(rel).parts
    name = parts[-1] if parts else ""
    return (
        any(p in _TESTING for p in parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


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
        if project_file(name) and not name.endswith(forwarders):
            if len(path) < DEPTH:
                path.append(f"{os.path.relpath(name)}:{frame.f_lineno}")
            func = f"{relative(name, base)}:{frame.f_code.co_qualname}"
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
    untraced: dict = field(default_factory=dict)
    projects: dict = field(default_factory=dict)

    def _consumer(self) -> tuple[str, str]:
        return getattr(self._local, "consumer", (self._scope, self._tag))

    @property
    def scope(self) -> str:
        return self._consumer()[0]

    @scope.setter
    def scope(self, value: str) -> None:
        self._scope = value
        self._export(CHILD_SCOPE, value)

    @property
    def tag(self) -> str:
        return self._consumer()[1]

    @tag.setter
    def tag(self, value: str) -> None:
        self._tag = value
        self._export(CHILD_TAG, value)

    def _export(self, name: str, value: str) -> None:
        """Hand a spawned interpreter the scope or tag it starts in."""
        if self.children and self._env:
            os.environ[name] = value

    def depth(self) -> int:
        """How many traced calls this thread is inside."""
        return getattr(self._local, "depth", 0)

    def record(
        self, op: str, key: tuple, where: tuple, seconds: float, result=None
    ) -> None:
        """Append a call made at `where` (`_where`), whatever goes wrong: a trace is
        never the reason a run fails."""
        try:
            params, inputs, size, unkeyable, arguments = key
            site, func, stack, exact = where
            call = Call(
                op,
                params,
                inputs,
                site,
                os.getpid(),
                seconds,
                self.scope,
                size,
                self.tag,
                bool(unkeyable),
                func,
                stack,
                exact,
                arguments,
                (
                    result.dtype.str
                    if op in _FFT and isinstance(result, np.ndarray)
                    else ""
                ),
                _result_bytes(result),
                unkeyable,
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

    def patch_all(self, load: bool = True) -> list[str]:
        """Wrap every primitive and every function the settings name whose module is
        imported, and with `load` import the ones the settings name; the names the settings
        insist on that did not resolve. What is imported later is wrapped when it loads.
        """
        insisted = settings()["pure"] + settings()["primitives"]
        with _quiet(self):  # importing a module is not a traced call
            for spec in PRIMITIVES:
                _patch(spec, load=False)
            return [spec for spec in insisted if not _patch(spec, load=load)]

    def __enter__(self) -> Trace:
        with _LOCK:
            if not _STACK:
                _follow_tasks()
            _STACK.append(self)
            if _HOOK not in sys.meta_path:
                sys.meta_path.insert(0, _HOOK)
            _monitor()
            self.patch_all(load=False)
        if self.children:
            # The child reads its settings from here, not from its own working directory.
            handed = {ENV + key.upper(): ",".join(settings()[key]) for key in _LISTS}
            self._env = export(
                {**handed, CHILD_OUTPUT: os.path.abspath(self.output),
                 CHILD_SCOPE: self._scope, CHILD_TAG: self._tag,
                 CHILD_BASE: settings()["base"]}
            )  # fmt: skip
        _warn_compiled()
        return self

    def __exit__(self, *_) -> None:
        restore(self._env)
        self._env = {}
        with _LOCK:
            if self in _STACK:
                _STACK.remove(self)
            if not _STACK:
                _restore()

    def dump(self, path: str | None = None) -> None:
        """Flush calls and aggregate library timings to `path` (else `output`) as JSON lines."""
        with self._lock:
            held, self.calls = self.calls, []
            costs, self.untraced = self.untraced, {}
            projects, self.projects = self.projects, {}
            self._flushed = time.monotonic()
        if held or costs or projects:
            where = path or self.output
            os.makedirs(os.path.dirname(os.path.abspath(where)), exist_ok=True)
            with open(where, "a", encoding="utf-8") as out:
                out.writelines(json.dumps(one.__dict__) + "\n" for one in held)
                if costs or projects:
                    out.write(
                        json.dumps({"untraced": costs, "projects": projects}) + "\n"
                    )


def _top() -> Trace | None:
    """The trace recording now."""
    return _STACK[-1] if _STACK else None


def _task(consumer, function, args, kwargs):
    """Restore the submitting consumer for one job in a reused executor."""
    trace = _top()
    if trace is None:
        return function(*args, **kwargs)
    local = trace._local
    before = getattr(local, "consumer", None)
    local.consumer = consumer
    try:
        return function(*args, **kwargs)
    finally:
        if before is None:
            del local.consumer
        else:
            local.consumer = before


def _submission(submit, process):
    @functools.wraps(submit)
    def submitted(executor, fn, /, *args, **kwargs):
        trace = _top()
        if trace is None or (process and not trace.children):
            return submit(executor, fn, *args, **kwargs)
        return submit(executor, _task, (trace.scope, trace.tag), fn, args, kwargs)

    return submitted


def _follow_tasks():
    for cls in (
        concurrent.futures.ThreadPoolExecutor,
        concurrent.futures.ProcessPoolExecutor,
    ):
        _PATCHED.append((cls, "submit", cls.submit))
        cls.submit = _submission(
            cls.submit, cls is concurrent.futures.ProcessPoolExecutor
        )


def _recorded(op: str, function):
    """`function` recording each call as `op` on the trace recording now (none: unrecorded).

    A recorded call made inside a recorded call, on the same thread, is the outer call's
    work, so a kernel's own numpy calls are not ops of their own and a kernel run twice on
    the same bytes is one duplicate and not a pile of small ones.
    """
    bind = _binder(function)
    if op in _FFT and bind is not None:
        bind = _fft_binder(bind)

    @functools.wraps(function)
    def traced(*args, **kwargs):
        trace = _top()
        if trace is None or trace.depth():
            return function(*args, **kwargs)
        trace._local.depth = 1
        try:
            where = _where(sys._getframe(1))
            key = _key(bind, args, kwargs)
            if key[3]:
                trace._local.depth = 0
            begin = time.perf_counter()
            result = None
            try:
                result = function(*args, **kwargs)
                return result
            finally:
                trace._local.depth = 1
                trace.record(op, key, where, time.perf_counter() - begin, result)
        finally:
            trace._local.depth = 0

    traced.__pysayme_wrapped__ = function
    return traced


def _wrap(spec: str, original):
    """`original` recorded; a memoised function is recorded beneath its cache, so a cache
    hit is not a repeat and only the calls that did the work are."""
    if hasattr(original, "cache_parameters") and hasattr(original, "__wrapped__"):
        inner = _recorded(spec, original.__wrapped__)
        wrapped = functools.lru_cache(**original.cache_parameters())(inner)
        wrapped.__pysayme_wrapped__ = original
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
        if spec in _WRAPPED:  # Resolution can trigger the import hook.
            return True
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


@contextlib.contextmanager
def _quiet(trace, on: bool = True):
    """With `on`, nothing called in the block is a traced call of `trace` (None: no
    trace); its depth as it was found after the block either way."""
    held = trace.depth() if trace else 0
    if trace and on:
        trace._local.depth = held + 1
    try:
        yield
    finally:
        if trace:
            trace._local.depth = held


def quiet_thread():
    """Suppress tracing of measurements only on the calling thread."""
    return _quiet(_top())


def _loaded(name: str) -> None:
    """Wrap what the settings and `PRIMITIVES` name in module `name`, which just loaded."""
    with _quiet(_top()):  # looking a name up may import a submodule
        for spec in (*PRIMITIVES, *settings()["pure"], *settings()["primitives"]):
            if spec.split(":")[0] == name:
                _patch(spec, load=False)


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
        quiet = not project_file(getattr(spec, "origin", None) or "")
        try:
            with _quiet(_top(), quiet):
                self.inner.exec_module(module)
        finally:
            if spec is not None and spec.loader is self:
                spec.loader = self.inner
            names = vars(module)  # past a class that refuses attributes
            if names.get("__loader__") is self:
                names["__loader__"] = self.inner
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
    os.environ[NO_JIT] = "1"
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
    """Warn of numba kernels already compiled when the JIT was meant to be off. A value
    is told by its type alone: reading ``__class__`` runs a proxy's hook."""
    dispatcher = getattr(sys.modules.get("numba.core.dispatcher"), "Dispatcher", None)
    if os.environ.get(NO_JIT) != "1" or dispatcher is None:
        return
    held = sorted(
        f"{holder.__name__}.{name}"
        for holder in list(sys.modules.values())
        if isinstance(holder, types.ModuleType)
        for name, value in list(vars(holder).items())
        if issubclass(type(value), dispatcher)
    )
    if held:
        warnings.warn(
            "numba kernels compiled before no_jit() are not recorded: "
            + ", ".join(held[:8])
            + (" ..." if len(held) > 8 else ""),
            RuntimeWarning,
            stacklevel=3,
        )


if os.environ.get(NO_JIT) == "1":
    no_jit()


def swap(values: dict) -> dict:
    """Set the environment variables `values` (name -> text); what each was, for
    `restore`."""
    saved = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    return saved


def export(values: dict) -> dict:
    """Hand the interpreters this process starts from now on the environment variables
    `values` (name -> text), with `_CHILD` (only ``sitecustomize.py``) ahead on their
    ``PYTHONPATH``; what each variable was, for `restore`. Tracing and a churn backend
    following a test's workers (`pysayme.workers`) both start a child this way."""
    saved = swap(values)
    saved.setdefault("PYTHONPATH", os.environ.get("PYTHONPATH"))
    ahead = saved["PYTHONPATH"]
    if _CHILD not in (ahead or "").split(os.pathsep):
        os.environ["PYTHONPATH"] = _CHILD + (os.pathsep + ahead if ahead else "")
    return saved


def restore(saved: dict) -> None:
    """The environment variables as `swap` or `export` found them."""
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


#: Keeps `multiprocessing.util.register_after_fork`'s weak reference alive.
_ANCHOR = type("_Anchor", (), {})()


def on_exit(leave) -> None:
    """Run `leave` as this process ends: at exit, and as a ``multiprocessing`` worker's
    finalizers run (it leaves through ``os._exit``, which skips ``atexit``). A worker's
    bootstrap clears the finalizers it inherited, then runs the after-fork hooks: the hook
    adds it again, so a worker forked from this process (a ``forkserver``'s) runs it too.
    """
    atexit.register(leave)
    multiprocessing.util.Finalize(None, leave, exitpriority=100)
    multiprocessing.util.register_after_fork(
        _ANCHOR,
        lambda _: multiprocessing.util.Finalize(None, leave, exitpriority=100),
    )


def start_child() -> None:
    """Trace this interpreter, which a traced process spawned, into its own file.

    ``sitecustomize.py`` calls this when ``PYSAYME_TRACE_CHILD_OUTPUT`` is set. The scope and tag
    default to those the parent had when it spawned the interpreter. Executor jobs carry
    their submitting consumer. A process forked from it (a ``forkserver``'s workers, the default
    start method on Linux from 3.14) traces on into a file of its own, without the calls
    the interpreter it forked from held.
    """
    out = os.environ[CHILD_OUTPUT]
    trace = Trace(output=f"{out}.child-{os.getpid()}", flush=FLUSH_CALLS)
    trace._scope = os.environ.get(CHILD_SCOPE, "-")
    trace._tag = os.environ.get(CHILD_TAG, "")
    trace.__enter__()  # pylint: disable=unnecessary-dunder-call

    def forked() -> None:
        trace.calls = []  # the forking process's to write
        trace.untraced = {}
        trace.projects = {}
        trace.output = f"{out}.child-{os.getpid()}"
        trace._lock = threading.Lock()
        trace._flushed = time.monotonic()

    os.register_at_fork(after_in_child=forked)

    def leave() -> None:
        trace.dump()
        if os.environ.get(DEBUG):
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

    on_exit(leave)


# -- the report -------------------------------------------------------------------------------


def _operation(call):
    """Compare corresponding successful transforms only at matching output precision."""
    op = call["op"]
    if op in _FFT and call.get("fft_dtype"):
        return (_FFT[op], call["fft_dtype"])
    return op


def _label(group):
    return " / ".join(sorted({call["op"] for call in group}))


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
        op = _operation(one)
        same[(one["scope"], op, one["params"], inputs)].append(one)
        if inputs:
            near[(one["scope"], op, inputs)].append(one)
    return same, near


def memory_size(n: int) -> str:
    """Format a byte count in binary units."""
    if abs(n) >= 1 << 20:
        return f"{n / (1 << 20):.1f} MiB"
    if abs(n) >= 1 << 10:
        return f"{n / (1 << 10):.1f} KiB"
    return f"{n} B"


def _largest_result(calls):
    """The most buffer memory retained by any single observed result."""
    return max((call.get("result_bytes") or 0 for call in calls), default=0) or None


def _retained(row):
    size = row.get("result_bytes")
    return f", largest result holds {memory_size(size)}" if size else ""


def _differences(group):
    """Remove unchanged scalar fields using the structured argument records."""
    variants = {}
    for call in group:
        key = call["params"]
        if key not in variants:
            variants[key] = [
                token for _, values in call.get("arguments", ()) for token in values
            ]
    if len(variants) < 2:
        return []
    common = set(next(iter(variants.values())))
    for tokens in variants.values():
        common.intersection_update(tokens)
    return [
        ",".join(token for token in tokens if token not in common)
        for tokens in variants.values()
    ]


def analyse(calls: list[dict]) -> tuple[list[dict], list[dict]]:
    """`(duplicates, siblings)` of a run's calls, each ranked by the time a merge saves."""
    same, near = _groups(calls)
    duplicates = []
    for (scope, _, params, _), group in same.items():
        if len(group) > 1:
            _, *rest = sorted(group, key=lambda c: c["seconds"], reverse=True)
            duplicates.append(
                {
                    "op": _label(group),
                    "params": params,
                    "scope": scope,
                    "calls": len(group),
                    "sites": sorted({c["site"].split("<")[0] for c in group}),
                    "paths": sorted({c["site"] for c in group})[:3],
                    "funcs": sorted({c.get("func", "?") for c in group}),
                    "processes": len({c["pid"] for c in group}),
                    "tags": sorted({c.get("tag", "") for c in group} - {""}),
                    "saving_s": sum(c["seconds"] for c in rest),
                    "result_bytes": _largest_result(group),
                    "bytes": group[0]["nbytes"],
                }
            )
    siblings = []
    for (scope, _, _), group in near.items():
        variants = _differences(group)
        if len(variants) > 1:
            siblings.append(
                {
                    "op": _label(group),
                    "scope": scope,
                    "variants": sorted(filter(None, variants))[:6],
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
        got["result_bytes"] = _largest_result((got, row))
        got["extra"] += row["calls"] - 1
    return sorted(folded.values(), key=lambda d: d["saving_s"], reverse=True)


def _share(seconds: float, total: float) -> str:
    """`seconds` in milliseconds and as a share of `total`."""
    part = 100.0 * seconds / total if total > 0 else 0.0
    return f"{seconds * 1e3:.1f} ms, {part:.1f}% of traced time"


def plural(count: int, noun: str) -> str:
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
    for (scope, _, _, _), group in _groups(calls)[0].items():
        if len(group) < 2:
            continue
        op = _label(group)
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
                    "result_bytes": _largest_result((original, one)),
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
        row["result_bytes"] = _largest_result((row, one))
    return rows


def _message(key: str, row: dict, total: float) -> str:
    made = sorted(row["inner"] - {row["shared"]})
    by = f" (made in {', '.join(made[:3])})" if made else ""
    return (
        f"{row['shared']} repeats {row['op']} on identical input{by}: "
        f"{plural(row['calls'], 'repeated call')} in "
        f"{plural(len(row['scopes']), 'test')} ({_share(row['seconds'], total)}; "
        f"information only){_retained(row)} via {' | '.join(sorted(row['paths'])[:3])} [{key}]"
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
    projects=None,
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
    sections = _sections(calls, NOTICE_ROWS, projects)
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
        _coverage_lines(sections),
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
        f"{plural(count, 'test-driven repeat')} left out of the gate (the shared "
        "function is test code; trace-tests = true gates them), most first:"
    ]
    return out + [
        f"  {row['calls']:6d}  {key}  {row['seconds']:.6g}s"
        for key, row in _ranked(rows)[:TEST_ROWS]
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
        f"  {row['calls']:6d}  {key}  ({_share(row['seconds'], total)}){_retained(row)}"
        for key, row in many[:NOTICE_ROWS]
    ]


def _from_process(suffix: str) -> bool:
    """Whether `suffix` is a worker's ``.gw0``, an interpreter's ``.child-123`` or both."""
    worker, spawned, child = suffix.partition(".child-")
    if spawned and not child.isdecimal():
        return False
    return not worker or worker[:3] == ".gw" and worker[3:].isdecimal()


def _companions(path: str) -> list[str]:
    """The files a worker (``path.gw0``) or a spawned interpreter (``path.child-123``)
    wrote beside the trace file `path`; nothing else that shares its stem."""
    beside = glob.glob(glob.escape(path) + ".*")
    return sorted(name for name in beside if _from_process(name[len(path) :]))


def clear(path: str) -> None:
    """Remove the trace file `path` and its `_companions`, so a run does not add to the
    last."""
    for stale in [path, *_companions(path)]:
        pathlib.Path(stale).unlink(missing_ok=True)


def _written(path: str) -> list[str]:
    """The files `path` names (a pattern is allowed) and its `_companions`."""
    return sorted(set(glob.glob(path)) | set(_companions(path)))


def read(path: str, costs=None, projects=None) -> list[dict]:
    """The calls of a trace file and of the files beside it a worker or child wrote; a
    pattern in `path` names its files."""
    names = _written(path)
    if not names:
        raise FileNotFoundError(path)
    calls = []
    for name in names:
        with open(name, encoding="utf-8") as lines:
            for row in (json.loads(line) for line in lines if line.strip()):
                if "untraced" not in row:
                    calls.append(row)
                    continue
                for key, table in (("untraced", costs), ("projects", projects)):
                    if table is None:
                        continue
                    for op, (count, seconds) in row.get(key, {}).items():
                        entry = table.setdefault(
                            op, {"op": op, "calls": 0, "seconds": 0.0}
                        )
                        entry["calls"] += count
                        entry["seconds"] += seconds
    return calls


def _listed(rows: list[dict]) -> list[dict]:
    """`rows` with their sets as sorted lists, so they serialise."""
    return [
        {**row, "scopes": sorted(row["scopes"]), "tags": sorted(row["tags"])}
        for row in rows
    ]


def _coverage_lines(data):
    out = []
    if data["unkeyable"]:
        out.append(
            f"{plural(data['unkeyable'], 'unkeyable call')} excluded from repeat detection:"
        )
        for row in data["unkeyable_calls"]:
            out.append(
                f"  {plural(row['calls'], 'call')}  {row['op']}  "
                f"argument {row['argument']}  via {row['site']}"
            )
    if data["projects"]:
        out.append(
            "Repeated project calls by inclusive time (consider trace-pure for pure functions):"
        )
        for row in data["projects"]:
            out.append(f"  {row['seconds']:.6g}s  {row['calls']} calls  {row['op']}")
    return out


def _sections(calls: list[dict], top: int, projects=None) -> dict:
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
    missed = {}
    for call in calls:
        if call.get("unkeyable"):
            op, arg = call["op"], call.get("unkeyable_argument") or "?"
            entry = missed.setdefault(
                (op, arg), {"op": op, "argument": arg, "site": call["site"], "calls": 0}
            )
            entry["calls"] += 1
    return {
        "projects": sorted(
            (row for row in (projects or {}).values() if row["calls"] > 1),
            key=lambda row: (-row["seconds"], row["op"]),
        )[:top],
        "unkeyable_calls": sorted(
            missed.values(), key=lambda row: (-row["calls"], row["op"], row["argument"])
        )[:top],
        "calls": len(calls),
        "unkeyable": sum(1 for c in calls if c.get("unkeyable")),
        "scopes": len({c["scope"] for c in calls}),
        "processes": len({c["pid"] for c in calls}),
        "traced_s": sum(c["seconds"] for c in calls if not c.get("unkeyable")),
        "repeated_s": sum(d["saving_s"] for d in duplicates),
        "duplicates": _listed(folded[:top]),
        "shared": _listed([r for r in folded if len(r["tags"]) > 1][:top]),
        "siblings": distinct[:top],
    }


def analysis(paths: list[str], top: int = 25) -> dict:
    """The report as data, including aggregate timing for untraced operations."""
    costs = {}
    projects = {}
    data = _sections(
        [one for path in paths for one in read(path, costs, projects)], top, projects
    )
    data["untraced"] = sorted(
        costs.values(), key=lambda row: (-row["seconds"], row["op"])
    )[:top]
    return data


def _shared_lines(data: dict) -> list[str]:
    if not data["shared"]:
        return []
    out = ["== shared: the same work done under more than one consumer"]
    for row in data["shared"]:
        out.append(
            f"  {_share(row['saving_s'], data['traced_s'])}  "
            f"{row['op']}({row['params'][:50]})  by {', '.join(row['tags'])}"
            f"{_retained(row)}\n      via {' | '.join(row['paths'])}"
        )
    return out


def _sibling_lines(data: dict) -> list[str]:
    if not data["siblings"]:
        return []
    out = ["== siblings: same op on the same input bytes, different parameters"]
    for row in data["siblings"]:
        examples = f"  e.g. {row['variants'][:3]}" if row["variants"] else ""
        out.append(
            f"  {row['seconds'] * 1e3:9.2f} ms  {row['count']} variants  {row['op']}"
            f"{examples}\n      at {', '.join(row['sites'][:4])}"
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
        f"time in keyable traced ops {data['traced_s']:.2f}s; in duplicate repeats "
        f"{data['repeated_s']:.2f}s\n",
        "== duplicates: same op, parameters and input bytes, more than once in a run",
    ]
    for row in data["duplicates"]:
        out.append(
            f"  {_share(row['saving_s'], data['traced_s'])}  {row['extra']:5d} repeats"
            f" in {len(row['scopes']):3d} runs  {row['op']}({row['params'][:60]})"
            f"{_retained(row)}\n      via {' | '.join(row['paths'])}"
        )
    for lines in (_shared_lines(data), _sibling_lines(data), _coverage_lines(data)):
        out += [""] + lines if lines else []
    if data["untraced"]:
        out += ["", "== library calls seen but not traced, by total time"]
        for row in data["untraced"]:
            out.append(
                f"  {row['seconds'] * 1e3:9.2f} ms  {row['calls']:5d} calls  {row['op']}"
            )
    return "\n".join(out)


# -- the pytest plugin ------------------------------------------------------------------------

_TRACE: Trace | None = None


def _output() -> str:
    """The file this process writes: the setting, with the xdist worker named."""
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    return settings()["output"] + (f".{worker}" if worker else "")


def _process() -> str:
    """``@<worker>`` under xdist, else empty: a scope that every worker runs on its own,
    such as collection or a session fixture, is a separate run in each worker."""
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    return f"@{worker}" if worker else ""


def fixture_scope(fixturedef, request) -> str:
    """The scope of one instance of a fixture wider than a test: its scope node, name and
    parameter index, in this process. Each instance runs once wherever pytest puts it, so
    its work is never a repeat of another instance's, whatever the order, split or
    number of workers."""
    param = f"[{request.param_index}]" if hasattr(request, "param") else ""
    return f"fixture:{request.node.nodeid}::{fixturedef.argname}{param}{_process()}"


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
    child = os.environ.pop(CHILD_OUTPUT, None)
    try:
        yield
    finally:
        if child is not None:
            os.environ[CHILD_OUTPUT] = child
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
            trace.scope = fixture_scope(fixturedef, request)
            try:
                return (yield)
            finally:
                trace.scope = before

    return FixtureScopes()


def pytest_collectstart(collector) -> None:
    """Work done while a module is imported or parametrised has a scope of its own, so it is
    not one pseudo-run with every other import."""
    if _TRACE is not None:
        _TRACE.scope = f"collect:{collector.nodeid}{_process()}"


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


def _projections(arguments, edges):
    """Intern prefixes and suffixes to omit each parameter in linear space."""
    fields = [(name, tuple(values)) for name, values in arguments]
    suffix = [0]
    for one in reversed(fields):
        suffix.append(edges.setdefault((suffix[-1], one), len(edges) + 1))
    prefix = 0
    for (name, values), right in zip(fields, reversed(suffix[:-1])):
        if values:
            yield (name, prefix, right), values
        prefix = edges.setdefault((prefix, (name, values)), len(edges) + 1)


def _suggest_scope(scopes):
    """Narrowest common pytest class or module for the consumers."""
    nodes = [
        scope.removeprefix("fixture:").split("[", 1)[0].split("::") for scope in scopes
    ]
    if len({node[0] for node in nodes}) > 1 or not nodes[0][0].endswith(".py"):
        return "session"
    if all(len(node) > 2 and node[1] == nodes[0][1] for node in nodes):
        return "class"
    return "module"


def cross_tests(calls) -> list[dict]:
    """Index calls across scopes, retaining the differing parameter for related work."""
    groups = collections.defaultdict(list)
    edges = {}
    for call in calls:
        inputs = tuple(call["inputs"])
        if (
            call.get("unkeyable")
            or call["scope"].startswith("collect:")
            or (inputs and all(value.startswith("C:") for value in inputs))
        ):
            continue
        base = _operation(call), inputs
        arguments = call.get("arguments", ())
        exact = tuple((name, tuple(values)) for name, values in arguments)
        groups[base, None, exact or call["params"]].append((call, ()))
        if inputs or len(arguments) > 1:
            for (name, left, right), variant in _projections(arguments, edges):
                groups[base, name, (left, right)].append((call, variant))
    rows = []
    for (_, argument, _), members in groups.items():
        if len(members) < 2:
            continue
        scopes = collections.defaultdict(float)
        variants = set()
        for call, variant in members:
            scopes[call["scope"]] += call["seconds"]
            if argument:
                variants.add(variant)
        if len(scopes) < 2 or (argument and len(variants) < 2):
            continue
        seconds = sum(scopes.values())
        rows.append(
            {
                "op": _label(call for call, _ in members),
                "scopes": sorted(scopes),
                "seconds": seconds,
                "saving_s": 0.0 if argument else seconds - max(scopes.values()),
                "count": len(members),
                "argument": argument,
                "fixture_scope": None if argument else _suggest_scope(scopes),
                "variants": sorted(",".join(v) for v in variants),
                "sites": sorted({c["site"] for c, _ in members}),
                "nbytes": members[0][0]["nbytes"],
                "result_bytes": (
                    None if argument else _largest_result(c for c, _ in members)
                ),
            }
        )
    return sorted(rows, key=lambda row: (-row["seconds"], row["op"], row["scopes"]))


def main(argv=None) -> int:
    """``report TRACE [TRACE ...] [--top N] [--json]``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["report"])
    parser.add_argument(
        "trace", nargs="+", help="trace files; ``F.*`` beside each are read too"
    )
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--json", action="store_true", help="the analysed rows as JSON")
    parser.add_argument(
        "--cross-tests", action="store_true", help="rank shared work across scopes"
    )
    args = parser.parse_args(argv)
    if args.cross_tests:
        rows = cross_tests(one for path in args.trace for one in read(path))
        if args.json:
            print(json.dumps({"cross_tests": rows}, indent=2))
        else:
            for row in rows[: args.top]:
                kind = (
                    f"vary {row['argument']} {row['variants']}"
                    if row["argument"]
                    else f"same inputs ({row['fixture_scope']} fixture)"
                )
                print(
                    f"{row['seconds']*1000:.2f} ms total  {row['op']}  "
                    f"{kind}{_retained(row)}  {', '.join(row['scopes'])}"
                )
    elif args.json:
        print(json.dumps(analysis(args.trace, args.top), indent=2))
    else:
        print(report(args.trace, args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
