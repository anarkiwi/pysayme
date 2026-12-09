"""Find redundant computation by tracing a run: the same operation on the same bytes.

The static passes find code that duplicates other code. This finds computation that is
repeated: a function called twice on identical input does the work twice, whether or not
any source line is copied. Use it as a pytest plugin or as a context manager.

    PYTHONPATH=tools python -m pytest -p trace_redundancy --no-cov
    python tools/trace_redundancy.py report redundancy-trace.jsonl [--top 25] [--json]

    with trace_redundancy.Trace() as trace:
        work()
    trace.dump("trace.jsonl")

It wraps numpy and scipy primitives that cost something (``PRIMITIVES``) and the functions
the settings name, and records for each call its op, its arguments' keys, the nearest
project frames that made it, the process and the wall time. An argument's key is its
name and value: a scalar by value, an array by a digest of its dtype, shape and bytes, a
list, tuple, dict or dataclass by what it holds. An argument that cannot be keyed (an
object with no value to read, a device tensor, an object array) makes the whole call
``unkeyable``: it is counted but never reported, so it can neither hide a repeat nor invent
one. Arguments are keyed before the call, so a function that overwrites its input is keyed
by what it was given, and a call is keyed by signature, so ``fft(x, 8)`` and ``fft(x, n=8)``
are one op.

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

Settings: ``[tool.trace_redundancy]`` in ``pyproject.toml``, each overridden by an
environment variable. See ``docs/trace.md``.

| key | variable | meaning |
|---|---|---|
| ``pure`` | ``REDUNDANCY_PURE`` | ``module:function`` to record: pure in their arguments |
| ``primitives`` | ``REDUNDANCY_PRIMITIVES`` | more ``module:function``, beside ``PRIMITIVES`` |
| ``forwarders`` | ``REDUNDANCY_FORWARDERS`` | files that only forward to a primitive, skipped |
| ``output`` | ``REDUNDANCY_TRACE`` | the trace file the plugin writes |
| ``children`` | ``REDUNDANCY_CHILDREN`` | trace spawned interpreters too (default true) |

``REDUNDANCY_NO_JIT=1``, or ``no_jit()`` before the project is imported, runs numba kernels
as Python and records each as one op. Kernels then run at interpreter speed, so counts are
meaningful in that mode and times are not.

Arrays are digested in full, so a trace is a measurement run and never a default.
"""

# The recorder reads a trace's per-thread depth, and the pytest hooks take the arguments
# pytest passes whether or not they are used.
# pylint: disable=protected-access,unused-argument

from __future__ import annotations

import argparse
import atexit
import collections
import dataclasses
import decimal
import enum
import fractions
import functools
import glob
import hashlib
import importlib
import inspect
import json
import multiprocessing.util
import os
import pathlib
import sys
import sysconfig
import threading
import time
import tomllib
import types
import warnings
from dataclasses import dataclass, field

import numpy as np
import pytest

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
#: The trace file the plugin writes, unless the settings name another.
OUTPUT = "redundancy-trace.jsonl"
#: Frames a call site names, innermost first.
DEPTH = 3
#: The longest scalar worth keying as written; a longer one is keyed by its digest.
SCALAR = 200
#: Nesting a container argument may have before it is called unkeyable.
NESTING = 6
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
_SETTINGS = ("pure", "primitives", "forwarders", "output", "children")
_LIBRARY = tuple(
    os.path.normpath(sysconfig.get_paths()[key])
    for key in ("stdlib", "platstdlib", "purelib", "platlib")
)
_SELF = os.path.abspath(__file__)
_TOOLS = os.path.dirname(_SELF)

#: The traces being recorded, innermost last; wrappers record on the last.
_STACK: list[Trace] = []
_LOCK = threading.RLock()
#: What is patched: `(holder, name, original)`, and each spec's original.
_PATCHED: list[tuple] = []
_WRAPPED: dict[str, object] = {}


@functools.cache
def settings() -> dict:
    """The tool's settings: ``[tool.trace_redundancy]``, then the environment."""
    table: dict = {}
    if os.path.isfile("pyproject.toml"):
        with open("pyproject.toml", "rb") as handle:
            table = tomllib.load(handle).get("tool", {}).get("trace_redundancy", {})
    unknown = set(table) - set(_SETTINGS)
    if unknown:
        raise ValueError(
            f"unknown [tool.trace_redundancy] keys: {', '.join(sorted(unknown))}"
        )

    def listed(variable: str, key: str) -> tuple:
        text = os.environ.get(variable)
        found = text.split(",") if text is not None else table.get(key, [])
        return tuple(one for one in found if one)

    children = os.environ.get("REDUNDANCY_CHILDREN")
    return {
        "pure": listed("REDUNDANCY_PURE", "pure"),
        "primitives": listed("REDUNDANCY_PRIMITIVES", "primitives"),
        "forwarders": listed("REDUNDANCY_FORWARDERS", "forwarders"),
        "output": os.environ.get("REDUNDANCY_TRACE", table.get("output", OUTPUT)),
        "children": (
            table.get("children", True) if children is None else children != "0"
        ),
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


# -- keying ---------------------------------------------------------------------------------


class _Unkeyable(Exception):
    """An argument has no value the key can state."""


def _constant(flat: np.ndarray) -> bool:
    """Whether every element of a flat array equals its first, a block at a time."""
    for at in range(0, flat.size, BLOCK):
        if not (flat[at : at + BLOCK] == flat[0]).all():
            return False
    return True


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
    elif isinstance(value, (types.FunctionType, types.BuiltinFunctionType, type)):
        scalars.append(
            f"{path}={getattr(value, '__module__', '')}.{value.__qualname__}"
        )
    else:
        raise _Unkeyable(path)
    return 0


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

    An ``out`` argument is where the result goes, not what it is computed from, so it is
    not part of the key.
    """
    scalars: list = []
    arrays: list = []
    size = 0
    try:
        for name, value in _named(bind, args, kwargs):
            if name != "out":
                size += _walk(value, name, scalars, arrays)
    except _Unkeyable:
        return "", (), 0, True
    return ",".join(scalars), tuple(arrays), size, False


# -- the trace --------------------------------------------------------------------------------


def _project(name: str) -> bool:
    """Whether a frame's file is project code: not this file, the standard library or an
    installed package."""
    path = os.path.normpath(name)
    return os.path.isabs(name) and path != _SELF and not path.startswith(_LIBRARY)


def _site(frame) -> str:
    """The nearest project frames from `frame` out, innermost first: ``a.py:9<b.py:4``."""
    forwarders = settings()["forwarders"]
    path = []
    while frame is not None and len(path) < DEPTH:
        name = frame.f_code.co_filename
        if _project(name) and not name.endswith(forwarders):
            path.append(f"{os.path.relpath(name)}:{frame.f_lineno}")
        frame = frame.f_back
    return "<".join(path) or "?"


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

    @property
    def scope(self) -> str:
        return self._scope

    @scope.setter
    def scope(self, value: str) -> None:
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

    def record(self, op: str, key: tuple, site: str, seconds: float) -> None:
        """Append a call, whatever goes wrong: a trace is never the reason a run fails."""
        try:
            params, inputs, size, unkeyable = key
            self.calls.append(
                Call(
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
                )
            )
        except Exception:  # pylint: disable=broad-exception-caught
            self.errors += 1

    def patch_all(self) -> list[str]:
        """Wrap every primitive and every function the settings name; the names that did not
        resolve and the settings insist on."""
        insisted = settings()["pure"] + settings()["primitives"]
        for spec in PRIMITIVES:
            _patch(spec)
        return [spec for spec in insisted if not _patch(spec)]

    def __enter__(self) -> Trace:
        with _LOCK:
            _STACK.append(self)
            self.patch_all()
        if self.children:
            self._env = {
                name: os.environ.get(name)
                for name in (
                    "REDUNDANCY_CHILD_OUTPUT",
                    "REDUNDANCY_SCOPE",
                    "REDUNDANCY_TAG",
                    "PYTHONPATH",
                )
            }
            os.environ["REDUNDANCY_CHILD_OUTPUT"] = self.output
            os.environ["REDUNDANCY_SCOPE"] = self._scope
            os.environ["REDUNDANCY_TAG"] = self._tag
            ahead = os.environ.get("PYTHONPATH")
            os.environ["PYTHONPATH"] = _TOOLS + (os.pathsep + ahead if ahead else "")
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
        held, self.calls = self.calls, []
        if held:
            with open(path or self.output, "a", encoding="utf-8") as out:
                out.writelines(json.dumps(one.__dict__) + "\n" for one in held)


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
            site = _site(sys._getframe(1))
            try:
                key = _key(bind, args, kwargs)
            except Exception:  # pylint: disable=broad-exception-caught
                key = ("", (), 0, True)  # an argument that fails to key is unkeyable
            begin = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                trace.record(op, key, site, time.perf_counter() - begin)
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


def _patch(spec: str) -> bool:
    """Wrap `module:attribute` where it lives and in every module that holds it, under any
    name; whether it resolved."""
    with _LOCK:
        if spec in _WRAPPED:
            return True
        module, attribute = spec.split(":")
        try:
            owner = importlib.import_module(module)
            original = getattr(owner, attribute)
        except (ImportError, AttributeError):
            return False
        wrapped = _wrap(spec, original)
        _WRAPPED[spec] = original
        for holder in list(sys.modules.values()):
            if not isinstance(holder, types.ModuleType):
                continue
            for name, value in list(vars(holder).items()):
                if value is original:
                    setattr(holder, name, wrapped)
                    _PATCHED.append((holder, name, original))
        return True


def _restore() -> None:
    """Put every patched name back."""
    for holder, name, original in reversed(_PATCHED):
        setattr(holder, name, original)
    _PATCHED.clear()
    _WRAPPED.clear()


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
    trace = Trace(output=f"{out}.child-{os.getpid()}")
    trace._scope = os.environ.get("REDUNDANCY_SCOPE", "-")
    trace._tag = os.environ.get("REDUNDANCY_TAG", "")
    trace.__enter__()  # pylint: disable=unnecessary-dunder-call
    # `multiprocessing` workers leave through `os._exit`, which skips `atexit`.
    multiprocessing.util.Finalize(None, trace.dump, exitpriority=100)
    atexit.register(trace.dump)


# -- the report -------------------------------------------------------------------------------


def analyse(calls: list[dict]) -> tuple[list[dict], list[dict]]:
    """`(duplicates, siblings)` of a run's calls, each ranked by the time a merge saves."""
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


def read(path: str) -> list[dict]:
    """The calls of a trace file and of the files beside it a worker or child wrote
    (``path.*``); a pattern in `path` names its files."""
    names = sorted(set(glob.glob(path)) | set(glob.glob(path + ".*")))
    if not names:
        raise FileNotFoundError(path)
    calls = []
    for name in names:
        with open(name, encoding="utf-8") as lines:
            calls += [json.loads(line) for line in lines if line.strip()]
    return calls


def _listed(rows: list[dict]) -> list[dict]:
    """`rows` with their sets as sorted lists, so they serialise."""
    return [
        {**row, "scopes": sorted(row["scopes"]), "tags": sorted(row["tags"])}
        for row in rows
    ]


def analysis(paths: list[str], top: int = 25) -> dict:
    """The report as data: counts, then `duplicates`, `shared` and `siblings` rows."""
    calls = [one for path in paths for one in read(path)]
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
            f"  {row['saving_s'] * 1e3:9.2f} ms  {row['extra']:5d} repeats"
            f" in {len(row['scopes']):3d} runs  {row['op']}({row['params'][:60]})"
            f"\n      via {' | '.join(row['paths'])}"
        )
    if data["shared"]:
        out.append("\n== shared: the same work done under more than one consumer")
        for row in data["shared"]:
            out.append(
                f"  {row['saving_s'] * 1e3:9.2f} ms  {row['op']}({row['params'][:50]})"
                f"  by {', '.join(row['tags'])}\n      via {' | '.join(row['paths'])}"
            )
    out.append("\n== siblings: same op on the same input bytes, different parameters")
    for row in data["siblings"]:
        out.append(
            f"  {row['seconds'] * 1e3:9.2f} ms  {row['count']} variants  {row['op']}"
            f"  e.g. {row['variants'][:3]}\n      at {', '.join(row['sites'][:4])}"
        )
    return "\n".join(out)


# -- the pytest plugin ------------------------------------------------------------------------

_TRACE: Trace | None = None


def _output() -> str:
    """The file this process writes: the setting, with the xdist worker named."""
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    return settings()["output"] + (f".{worker}" if worker else "")


def pytest_configure(config) -> None:
    """Start tracing before any test module is imported. The controller clears what an
    earlier run left, so a second run does not double every call."""
    global _TRACE  # pylint: disable=global-statement
    if _TRACE is None:
        if "PYTEST_XDIST_WORKER" not in os.environ:
            base = settings()["output"]
            for stale in [base, *glob.glob(base + ".*")]:
                pathlib.Path(stale).unlink(missing_ok=True)
        _TRACE = Trace(output=_output(), children=settings()["children"])
        _TRACE.__enter__()  # pylint: disable=unnecessary-dunder-call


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
            pytest.exit(
                "[tool.trace_redundancy] names that do not resolve: "
                + ", ".join(missing),
                returncode=4,
            )


def pytest_runtest_setup(item) -> None:
    """A test is a scope."""
    if _TRACE is not None:
        _TRACE.scope = item.nodeid


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(fixturedef, request):
    """A module- or session-scoped fixture is set up during whichever test needs it first:
    its work is its own scope, not that test's."""
    trace = _TRACE
    if trace is None or fixturedef.scope == "function":
        return (yield)
    before = trace.scope
    trace.scope = f"fixture:{fixturedef.argname}"
    try:
        return (yield)
    finally:
        trace.scope = before


def pytest_runtest_teardown(item) -> None:
    """Keep what the test traced."""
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
