"""Find redundant computation by tracing a run: the same operation on the same bytes.

The static passes find code that duplicates other code. This finds computation that is
repeated: a function called twice on identical input does the work twice, whether or not
any source line is copied. Use it as a pytest plugin or as a context manager.

    PYTHONPATH=tools python -m pytest -p trace_redundancy -n0 --no-cov
    python tools/trace_redundancy.py report redundancy-trace.jsonl [--top 25]

    with trace_redundancy.Trace() as trace:
        work()
    trace.dump("trace.jsonl")

It wraps numpy and scipy primitives that cost something (``PRIMITIVES``) and any project
functions named in the settings, and records for each call its op, its scalar parameters,
a digest of every array argument, the nearest project frames that made it, the process and
the wall time. A run is the unit (one test, or one ``with Trace()`` block). The report has
three sections:

- duplicates: the same op, parameters and input bytes more than once in a run, ranked by
  the time of every call after the first. Merge them by calling once, or cache.
- shared: duplicates made under more than one ``Trace.tag`` (a consumer such as a sensor
  or a pass), so work that several consumers repeat shows as one finding.
- siblings: the same op on the same input bytes under different parameters (a signal
  transformed at two sizes). They cannot merge as they stand, but one lower-level product
  may feed both.

A constant array (zeros, a DC level) repeats by coincidence and is left out. A traced call
made inside a traced call is the outer call's work.

Settings: ``[tool.trace_redundancy]`` in ``pyproject.toml``, each overridden by an
environment variable.

| key | variable | meaning |
|---|---|---|
| ``pure`` | ``REDUNDANCY_PURE`` | ``module:function`` of project functions that are pure in |
| | | their arguments, recorded as ops (comma separated in the variable) |
| ``forwarders`` | ``REDUNDANCY_FORWARDERS`` | file names of project modules that only |
| | | forward to a primitive, skipped when naming a call site |
| ``output`` | ``REDUNDANCY_TRACE`` | the trace file the plugin appends to |

``REDUNDANCY_NO_JIT=1``, or ``no_jit()`` before the project is imported, runs numba kernels
as Python and records each as one op. Kernels then run at interpreter speed, so counts are
meaningful in that mode and times are not.

Arrays are digested in full, so a trace is a measurement run and never a default. Run the
plugin with ``-n0``: workers would append to one file.
"""

# The recorder owns the trace's busy counter, and the pytest hooks take the arguments
# pytest passes whether or not they are used.
# pylint: disable=protected-access,unused-argument

from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import importlib
import json
import os
import sys
import sysconfig
import time
import tomllib
from dataclasses import dataclass, field

import numpy as np

#: `module:attribute` of each costly primitive. Patched where its module is already
#: imported, and in every module that imported it by name.
PRIMITIVES = (
    "numpy:convolve",
    "numpy:correlate",
    "numpy:unwrap",
    "numpy.fft:fft",
    "numpy.fft:ifft",
    "numpy.fft:rfft",
    "numpy.fft:irfft",
    "numpy.linalg:lstsq",
    "scipy.fft:fft",
    "scipy.fft:ifft",
    "scipy.fft:rfft",
    "scipy.fft:irfft",
    "scipy.signal:resample_poly",
    "scipy.signal:lfilter",
    "scipy.signal:sosfilt",
    "scipy.signal:fftconvolve",
    "scipy.signal:welch",
    "scipy.signal:firwin",
    "scipy.signal:spectrogram",
    "scipy.signal:stft",
)
#: The trace file the plugin appends to, unless the settings name another.
OUTPUT = "redundancy-trace.jsonl"
#: Frames a call site names, innermost first.
DEPTH = 3
#: The longest scalar argument worth keying on, as its repr.
SCALAR = 200

#: The trace recording kernels and wrapped functions; set while a `Trace` is entered.
ACTIVE: Trace | None = None

_LIBRARY = tuple(
    os.path.normpath(sysconfig.get_paths()[key])
    for key in ("stdlib", "platstdlib", "purelib", "platlib")
)
_SELF = os.path.abspath(__file__)


@functools.cache
def settings() -> dict:
    """`pure`, `forwarders` and `output`: ``[tool.trace_redundancy]``, then the environment."""
    table: dict = {}
    if os.path.isfile("pyproject.toml"):
        with open("pyproject.toml", "rb") as handle:
            table = tomllib.load(handle).get("tool", {}).get("trace_redundancy", {})
    unknown = set(table) - {"pure", "forwarders", "output"}
    if unknown:
        raise ValueError(
            f"unknown [tool.trace_redundancy] keys: {', '.join(sorted(unknown))}"
        )

    def listed(variable: str, key: str) -> tuple:
        text = os.environ.get(variable)
        found = text.split(",") if text is not None else table.get(key, [])
        return tuple(one for one in found if one)

    return {
        "pure": listed("REDUNDANCY_PURE", "pure"),
        "forwarders": listed("REDUNDANCY_FORWARDERS", "forwarders"),
        "output": os.environ.get("REDUNDANCY_TRACE", table.get("output", OUTPUT)),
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


def _project(name: str) -> bool:
    """Whether a frame's file is project code: not this file, the standard library or an
    installed package."""
    path = os.path.normpath(name)
    return os.path.isabs(name) and path != _SELF and not path.startswith(_LIBRARY)


def _digest(value) -> str | None:
    """A content digest of an array (dtype, shape and bytes), None for anything else.

    A constant array's digest starts ``C:``: such arrays repeat by coincidence.
    """
    if not isinstance(value, np.ndarray):
        return None
    held = np.ascontiguousarray(value)
    key = f"{held.dtype.str}{held.shape}".encode()
    flat = held.view(np.uint8) if held.size else b""
    constant = held.size > 1 and bool((held == held.flat[0]).all())
    return ("C:" if constant else "") + hashlib.blake2b(
        flat, key=key[:64], digest_size=12
    ).hexdigest()


def _site() -> str:
    """The nearest project frames, innermost first: ``a.py:9<b.py:4``."""
    forwarders = settings()["forwarders"]
    frame, path = sys._getframe(2), []
    while frame is not None and len(path) < DEPTH:
        name = frame.f_code.co_filename
        if _project(name) and not name.endswith(forwarders):
            path.append(f"{os.path.relpath(name)}:{frame.f_lineno}")
        frame = frame.f_back
    return "<".join(path) or "?"


def _scalar(value) -> bool:
    plain = (int, float, complex, str, bool, tuple, type(None), np.generic)
    return isinstance(value, plain) and len(repr(value)) < SCALAR


@dataclass
class Trace:
    """The calls made while it is entered, by scope and tag."""

    calls: list = field(default_factory=list)
    scope: str = "-"
    #: Who is running (a sensor, a pass): what a repeat is counted across.
    tag: str = ""
    _undo: list = field(default_factory=list)
    _busy: int = 0

    def record(self, op: str, args: tuple, kwargs: dict, seconds: float) -> None:
        """Append a call: its scalar parameters and the digest of each array argument."""
        named = sorted(kwargs.items())
        scalars, inputs, size = [], [], 0
        for key, value in [(None, one) for one in args] + named:
            digest = _digest(value)
            if digest is not None:
                inputs.append(digest)
                size += value.nbytes
            elif _scalar(value):
                scalars.append(repr(value) if key is None else f"{key}={value!r}")
        self.calls.append(
            Call(
                op,
                ",".join(scalars),
                tuple(inputs),
                _site(),
                os.getpid(),
                seconds,
                self.scope,
                size,
                self.tag,
            )
        )

    def patch(self, spec: str) -> None:
        """Wrap `module:attribute` where it lives and in every module that imported it."""
        module, attribute = spec.split(":")
        try:
            owner = importlib.import_module(module)
            original = getattr(owner, attribute)
        except (ImportError, AttributeError):
            return
        if hasattr(original, "__redundancy_wrapped__"):
            return
        wrapped = _recorded(spec, original, lambda: self)
        for holder in list(sys.modules.values()):
            if holder is None or not hasattr(holder, "__dict__"):
                continue
            for name, value in list(vars(holder).items()):
                if value is original and (holder is owner or name == attribute):
                    setattr(holder, name, wrapped)
                    self._undo.append((holder, name, original))

    def patch_all(self) -> None:
        """Wrap every primitive and every function the settings name."""
        for spec in PRIMITIVES + settings()["pure"]:
            self.patch(spec)

    def __enter__(self) -> Trace:
        global ACTIVE  # pylint: disable=global-statement
        ACTIVE = self
        self.patch_all()
        return self

    def __exit__(self, *_) -> None:
        global ACTIVE  # pylint: disable=global-statement
        ACTIVE = None
        for holder, name, original in reversed(self._undo):
            setattr(holder, name, original)
        self._undo.clear()

    def dump(self, path: str) -> None:
        """Append the calls to `path` as JSON lines and forget them."""
        with open(path, "a", encoding="utf-8") as out:
            for one in self.calls:
                out.write(json.dumps(one.__dict__) + "\n")
        self.calls.clear()


def _recorded(op: str, function, current):
    """`function` recording each call as `op` on the trace `current()` names (None: none).

    A recorded call made by a recorded call is the outer call's work, so a kernel's own
    numpy calls are not ops of their own, and a kernel run twice on the same bytes is one
    duplicate and not a pile of small ones.
    """

    @functools.wraps(function)
    def traced(*args, **kwargs):
        trace = current()
        if trace is None or trace._busy:
            return function(*args, **kwargs)
        trace._busy += 1
        begin = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            seconds = time.perf_counter() - begin
            trace._busy -= 1
            trace.record(op, args, kwargs, seconds)

    traced.__redundancy_wrapped__ = function
    return traced


def _kernel(function):
    """A would-be jitted kernel as the plain function, recorded as one op while a trace is
    active."""
    module = function.__module__.rsplit(".", 1)[-1]
    return _recorded(f"numba:{module}.{function.__name__}", function, lambda: ACTIVE)


def no_jit() -> None:
    """Run every numba kernel as Python, each recorded as an op. Call before the project is
    imported.

    ``numba.njit`` and ``numba.jit`` are replaced, so a kernel declared after this is the
    plain function behind a recorder, whether it is written ``@njit``,
    ``@njit(cache=True, ...)`` or ``@numba.njit("f8(f8)")``. ``vectorize`` and the other
    decorators are not replaced.
    """
    os.environ["NUMBA_DISABLE_JIT"] = "1"
    try:
        import numba  # pylint: disable=import-outside-toplevel
    except ImportError:
        return

    def decorate(*args, **_):
        if len(args) == 1 and callable(args[0]):  # bare `@njit`
            return _kernel(args[0])
        return _kernel  # `@njit(...)`: a signature or keywords first

    numba.njit = numba.jit = decorate


if os.environ.get("REDUNDANCY_NO_JIT") == "1":
    no_jit()


def analyse(calls: list[dict]) -> tuple[list[dict], list[dict]]:
    """`(duplicates, siblings)` of a run's calls, each ranked by the time a merge saves."""
    same: dict = collections.defaultdict(list)
    near: dict = collections.defaultdict(list)
    for one in calls:
        inputs = tuple(one["inputs"])
        if inputs and all(digest.startswith("C:") for digest in inputs):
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
    """Duplicates of different scopes (tests) naming the same sites folded together, so a
    pattern seen in many runs ranks above a one-off."""
    folded: dict = {}
    for row in rows:
        key = (row["op"], tuple(row["sites"]))
        got = folded.setdefault(
            key, {**row, "scopes": set(), "saving_s": 0.0, "extra": 0}
        )
        got["scopes"].add(row["scope"])
        got["saving_s"] += row["saving_s"]
        got["extra"] += row["calls"] - 1
    return sorted(folded.values(), key=lambda d: d["saving_s"], reverse=True)


def report(path: str, top: int = 25) -> str:
    """The text report of the trace file at `path`: at most `top` rows to a section."""
    with open(path, encoding="utf-8") as lines:
        calls = [json.loads(line) for line in lines if line.strip()]
    duplicates, siblings = analyse(calls)
    scopes = len({c["scope"] for c in calls})
    out = [f"{len(calls)} traced calls, {scopes} scopes\n"]
    out.append(
        f"time in traced ops {sum(c['seconds'] for c in calls):.2f}s; in duplicate "
        f"repeats {sum(d['saving_s'] for d in duplicates):.2f}s\n"
    )
    out.append(
        "== duplicates: same op, parameters and input bytes, more than once in a run"
    )
    for row in merge_scopes(duplicates)[:top]:
        out.append(
            f"  {row['saving_s'] * 1e3:9.2f} ms  {row['extra']:5d} repeats"
            f" in {len(row['scopes']):3d} runs  {row['op']}({row['params'][:60]})"
            f"\n      via {' | '.join(row['paths'])}"
        )
    shared = [d for d in duplicates if len(d["tags"]) > 1]
    if shared:
        out.append("\n== shared: the same work done under more than one consumer")
        for row in shared[:top]:
            out.append(
                f"  {row['saving_s'] * 1e3:9.2f} ms  {row['op']}({row['params'][:50]})"
                f"  by {', '.join(row['tags'])}\n      via {' | '.join(row['paths'])}"
            )
    out.append("\n== siblings: same op on the same input bytes, different parameters")
    seen: set = set()
    for row in siblings:
        key = (row["op"], tuple(row["sites"]))
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > top:
            break
        out.append(
            f"  {row['seconds'] * 1e3:9.2f} ms  {row['count']} variants  {row['op']}"
            f"  e.g. {row['variants'][:3]}\n      at {', '.join(row['sites'][:4])}"
        )
    return "\n".join(out)


_TRACE: Trace | None = None


def pytest_configure(config) -> None:
    """Start tracing before any test module is imported."""
    global _TRACE  # pylint: disable=global-statement
    if _TRACE is None:
        _TRACE = Trace()
        _TRACE.__enter__()  # pylint: disable=unnecessary-dunder-call


def pytest_collection_finish(session) -> None:
    """Wrap the names the collected test modules hold now they are imported."""
    if _TRACE is not None:
        _TRACE.patch_all()


def pytest_runtest_setup(item) -> None:
    """A test is a scope."""
    if _TRACE is not None:
        _TRACE.scope = item.nodeid


def pytest_runtest_teardown(item) -> None:
    """Keep what the test traced."""
    if _TRACE is not None:
        _TRACE.dump(settings()["output"])


def pytest_unconfigure(config) -> None:
    """Stop tracing and restore every name."""
    global _TRACE  # pylint: disable=global-statement
    if _TRACE is not None:
        _TRACE.dump(settings()["output"])
        _TRACE.__exit__()
        _TRACE = None


def main(argv=None) -> int:
    """``report TRACE [--top N]``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["report"])
    parser.add_argument("trace")
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args(argv)
    print(report(args.trace, args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
