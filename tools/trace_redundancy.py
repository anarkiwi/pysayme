"""Find redundant computation by tracing a run: the same operation on the same bytes, twice.

A prototype of a dynamic pass beside pysayme's static ones. Use it as a pytest plugin
(``-p trace_redundancy``) or as a context manager. It wraps

- numpy / scipy primitives that cost something (``PRIMITIVES``), and
- project functions named in ``REDUNDANCY_PURE`` (``module:function``, comma separated)
  that are pure in their arguments,

and records for each call ``(op, scalar parameters, digest of every array argument)``, the
nearest project frames that made it, the process and the wall time. A run is the unit (one
test, or one ``with Trace()`` block): a key seen twice in a run is a duplicate, and the time
of every call after the first is the saving.

- ``duplicates``: identical op, parameters and input bytes. Merge by calling once, or cache.
- ``siblings``: identical op and input bytes, different parameters (one signal transformed
  at two sizes). Not mergeable as they stand; a shared lower-level product may feed both.
- ``shared``: a duplicate made under more than one ``Trace.tag`` (a consumer: a sensor, a
  pass).

``REDUNDANCY_NO_JIT=1`` (or ``no_jit()`` before the project is imported) runs numba kernels
as Python and records each as one op. Arrays are digested in full, so a trace is a
measurement run, never a default.

    PYTHONPATH=tools python -m pytest -p trace_redundancy -n0 --no-cov -p no:pysayme
    python tools/trace_redundancy.py report redundancy-trace.jsonl [--top 25]

Environment: ``REDUNDANCY_TRACE`` (output file), ``REDUNDANCY_PURE`` (ops to record) and
``REDUNDANCY_FORWARDERS`` (file names of project modules that only forward to a primitive,
skipped when naming a call site).
"""

# The recorder owns the trace's busy counter and the pytest hooks take the arguments pytest passes.
# pylint: disable=protected-access,global-statement,unused-argument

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
from dataclasses import dataclass, field

import numpy as np

#: `module:attribute` of each costly primitive. Patched where the module is already imported or
#: when it is.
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

#: Project functions that are pure in their arguments and not memoised, `module:function`; none
#: by default.
PURE = tuple(one for one in os.environ.get("REDUNDANCY_PURE", "").split(",") if one)
#: Project modules that only forward to a primitive: the call site is whoever called them.
FORWARDERS = tuple(
    one for one in os.environ.get("REDUNDANCY_FORWARDERS", "").split(",") if one
)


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


_LIBRARY = tuple(
    os.path.normpath(sysconfig.get_paths()[key])
    for key in ("stdlib", "platstdlib", "purelib", "platlib")
)


def _project(name: str) -> bool:
    """Whether a frame's file is project code: not this file, the standard library or an
    installed package."""
    return (
        os.path.isabs(name)
        and name != os.path.abspath(__file__)
        and not os.path.normpath(name).startswith(_LIBRARY)
    )


@dataclass
class Trace:
    """The calls of one process, by scope; `with Trace() as t` patches and restores."""

    calls: list = field(default_factory=list)
    scope: str = "-"
    # Who is running (a sensor, a pass): what a cross-consumer repeat is counted over.
    tag: str = ""
    out: str = field(
        default_factory=lambda: os.environ.get(
            "REDUNDANCY_TRACE", "redundancy-trace.jsonl"
        )
    )
    _undo: list = field(default_factory=list)
    _busy: int = 0

    # -- keying -------------------------------------------------------------------------------

    @staticmethod
    def digest(value) -> str | None:
        """A content digest of an array argument (dtype, shape and bytes), None for anything
        else."""
        if isinstance(value, np.ndarray):
            held = np.ascontiguousarray(value)
            head = f"{held.dtype.str}{held.shape}".encode()
            flat = held.view(np.uint8) if held.size else b""
            tag = (
                "C:" if held.size > 1 and bool((held == held.flat[0]).all()) else ""
            )  # zeros, a DC level
            return (
                tag + hashlib.blake2b(flat, key=head[:64], digest_size=12).hexdigest()
            )
        return None

    @staticmethod
    def site() -> str:
        """The nearest project frames (not this file, not a forwarder), innermost first,
        `a.py:9<b.py:4`."""
        frame, path = sys._getframe(2), []
        while frame is not None and len(path) < 3:
            name = frame.f_code.co_filename
            if _project(name) and not name.endswith(FORWARDERS):
                path.append(f"{os.path.relpath(name)}:{frame.f_lineno}")
            frame = frame.f_back
        return "<".join(path) or "?"

    def record(self, op: str, args: tuple, kwargs: dict, seconds: float) -> None:
        arrays = [self.digest(one) for one in args] + [
            self.digest(v) for _, v in sorted(kwargs.items())
        ]
        scalars = [
            repr(one) for one in args if self.digest(one) is None and _plain(one)
        ]
        scalars += [
            f"{k}={v!r}"
            for k, v in sorted(kwargs.items())
            if self.digest(v) is None and _plain(v)
        ]
        size = sum(
            one.nbytes
            for one in list(args) + list(kwargs.values())
            if isinstance(one, np.ndarray)
        )
        self.calls.append(
            Call(
                op,
                ",".join(scalars),
                tuple(a for a in arrays if a),
                self.site(),
                os.getpid(),
                seconds,
                self.scope,
                size,
                self.tag,
            )
        )

    # -- patching -----------------------------------------------------------------------------

    def wrap(self, op: str, function):
        return _recorded(op, function, lambda: self)

    def patch(self, spec: str) -> None:
        """Replace `module:attribute` in its module and in every loaded module that imported it
        by name."""
        module, attribute = spec.split(":")
        try:
            owner = importlib.import_module(module)
            original = getattr(owner, attribute)
        except (ImportError, AttributeError):
            return
        if hasattr(original, "__redundancy_wrapped__"):
            return
        wrapped = self.wrap(spec, original)
        for holder in list(sys.modules.values()):
            if holder is None or not hasattr(holder, "__dict__"):
                continue
            for name, value in list(vars(holder).items()):
                if value is original and (holder is owner or name == attribute):
                    setattr(holder, name, wrapped)
                    self._undo.append((holder, name, original))

    def __enter__(self) -> "Trace":
        global ACTIVE  # pylint: disable=global-statement
        ACTIVE = self
        for spec in PRIMITIVES + PURE:
            self.patch(spec)
        return self

    def __exit__(self, *_) -> None:
        global ACTIVE  # pylint: disable=global-statement
        ACTIVE = None
        for holder, name, original in reversed(self._undo):
            setattr(holder, name, original)
        self._undo.clear()

    def dump(self, path: str) -> None:
        with open(path, "a", encoding="utf-8") as out:
            for one in self.calls:
                out.write(json.dumps(one.__dict__) + "\n")
        self.calls.clear()


def _plain(value) -> bool:
    return (
        isinstance(
            value, (int, float, complex, str, bool, tuple, type(None), np.generic)
        )
        and len(repr(value)) < 200
    )


# -- numba ------------------------------------------------------------------------------------

#: The trace a kernel call is recorded on; set while a `Trace` is entered.
ACTIVE: "Trace | None" = None


def _recorded(op: str, function, current):
    """`function` recording each call as `op` on the trace `current()` names (None: unrecorded).

    A recorded call made by a recorded call is the outer call's work, so a kernel's own numpy
    calls are
    not ops of their own and one run twice on the same bytes is one duplicate, not a pile of
    small ones.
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
    """`function`, a would-be jitted kernel, as plain Python recorded as one op while a trace is
    active."""
    op = f"numba:{function.__module__.rsplit('.', 1)[-1]}.{function.__name__}"
    return _recorded(op, function, lambda: ACTIVE)


def no_jit() -> None:
    """Run every numba kernel as Python, each recorded as an op: call before the package is
       imported.

    `numba.njit` and `numba.jit` are replaced, so a kernel declared after this is the plain
    function behind a
    recorder, whether it is written `@njit`, `@njit(cache=True, ...)` or
    `@numba.njit("f8(f8)")`. Kernels run
    at interpreter speed, so a trace in this mode is for finding repeats, not for timing the kernel.
    """
    os.environ["NUMBA_DISABLE_JIT"] = "1"
    try:
        import numba  # pylint: disable=import-outside-toplevel
    except ImportError:
        return

    def decorate(*args, **_):
        if len(args) == 1 and callable(args[0]):  # bare `@njit`
            return _kernel(args[0])
        return _kernel  # `@njit(...)`, signature or keywords first

    numba.njit = numba.jit = decorate


if os.environ.get("REDUNDANCY_NO_JIT") == "1":
    no_jit()


# -- analysis ---------------------------------------------------------------------------------


def analyse(calls: list[dict]) -> tuple[list[dict], list[dict]]:
    """`(duplicates, siblings)` of a run's calls, each ranked by the time a merge would save."""
    same: dict = collections.defaultdict(list)
    near: dict = collections.defaultdict(list)
    for one in calls:
        if one["inputs"] and all(d.startswith("C:") for d in one["inputs"]):
            continue  # a constant array repeats by coincidence: a test's zeros, not shared work
        same[(one["scope"], one["op"], one["params"], tuple(one["inputs"]))].append(one)
        if one["inputs"]:
            near[(one["scope"], one["op"], tuple(one["inputs"]))].append(one)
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
    """Fold duplicate rows of different scopes (tests) naming the same sites: how often one
    recurs."""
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
    with open(path, encoding="utf-8") as lines:
        calls = [json.loads(line) for line in lines if line.strip()]
    duplicates, siblings = analyse(calls)
    out = [f"{len(calls)} traced calls, {len({c['scope'] for c in calls})} scopes\n"]
    total = sum(c["seconds"] for c in calls)
    out.append(
        f"time in traced ops {total:.2f}s; in duplicate repeats "
        f"{sum(d['saving_s'] for d in duplicates):.2f}s\n"
    )
    out.append(
        "== duplicates: same op, parameters and input bytes, more than once in a run"
    )
    for row in merge_scopes(duplicates)[:top]:
        out.append(
            f"  {row['saving_s'] * 1e3:9.2f} ms  {row['extra']:5d} repeats"
            f" in {len(row['scopes']):3d} runs"
            f"  {row['op']}({row['params'][:60]})"
            f"\n      via {' | '.join(row['paths'])}"
        )
    shared = [d for d in duplicates if len(d["tags"]) > 1]
    if shared:
        out.append(
            "\n== shared: the same work done under more than one consumer (sensor or pass)"
        )
        for row in shared[:top]:
            out.append(
                f"  {row['saving_s'] * 1e3:9.2f} ms  {row['op']}({row['params'][:50]})"
                f"  by {', '.join(row['tags'])}"
                f"\n      via {' | '.join(row['paths'])}"
            )
    out.append(
        "\n== siblings: same op on the same input bytes with different parameters"
    )
    seen = set()
    for row in siblings:
        key = (row["op"], tuple(row["sites"]))
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > top:
            break
        out.append(
            f"  {row['seconds'] * 1e3:9.2f} ms  {row['count']} variants  {row['op']}"
            f"  e.g. {row['variants'][:3]}"
            f"\n      at {', '.join(row['sites'][:4])}"
        )
    return "\n".join(out)


# -- pytest plugin ---------------------------------------------------------------

_TRACE: Trace | None = None


def pytest_configure(config) -> None:
    global _TRACE
    if _TRACE is None:
        _TRACE = Trace()
        _TRACE.__enter__()  # pylint: disable=unnecessary-dunder-call


def pytest_collection_finish(
    session,
) -> None:  # modules are imported now: patch the names they hold
    if _TRACE is not None:
        for spec in PRIMITIVES + PURE:
            _TRACE.patch(spec)


def pytest_runtest_setup(item) -> None:
    if _TRACE is not None:
        _TRACE.scope = item.nodeid


def pytest_runtest_teardown(item) -> None:
    if _TRACE is not None:
        _TRACE.dump(_TRACE.out)


def pytest_unconfigure(config) -> None:
    global _TRACE
    if _TRACE is not None:
        _TRACE.dump(_TRACE.out)
        _TRACE.__exit__()
        _TRACE = None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["report"])
    parser.add_argument("trace")
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args(argv)
    print(report(args.trace, args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
