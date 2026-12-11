"""Per-invocation peak memory of project functions, and the lines that hold it.

Two passes over the test suite, both with ``tracemalloc`` (numpy reports its buffers to it):

1. **Survey** (``PYSAYME_PEAK=<records>``): ``sys.monitoring`` numbers each project call
   and keeps, per call, the most memory held above what was held at its start (its
   ``excess``), with the bytes of its array arguments and of the arrays it returned. A
   nested call keeps its own peak: ``reset_peak`` at each entry, and the parent folds the
   peak it had reached and each child's into its own. ``over`` is ``excess - max(in,
   out)``, what a call held beyond its inputs and its result; ``ratio`` is ``over`` for
   their size (the larger of the two). Per function the call with the highest ratio and
   the one with the most ``over`` are kept, with the test each ran in and the callee the
   peak was reached inside, if any. Inputs count the arrays of any array-API library, in
   containers and in objects' fields (``self``) too. A first call at an input size that a
   later call as large held under half of, and that left at least half the difference
   allocated when it returned, paid a one-time cost (a cache, a plan): it is left out, and
   counted. So is a call that imported a module and left at least half its peak behind.
   A test that starts, stops, clears or resets ``tracemalloc`` itself is survived where
   it can be (`Guard`) and named.
2. **Focus** (``PYSAYME_PEAK_FOCUS=<func>``), one test at a time: while the function runs,
   every call is watched. At each new high-water mark a snapshot (25 frames) is taken; the
   last one, near the peak, gives the live blocks the call made, by the project line and
   the line inside the dependency that allocated them. The peak inside each C call
   (memory a numpy or LAPACK routine allocates and frees before it returns) is charged to
   the Python line that made the call, the dependency's own line when a library made it.
   With ``PYSAYME_PEAK_GIVEN``, the survey's input size, a call of that size that repeats
   one already made in the test is reported before a first call.

The survey runs apart from ``trace``: digesting arrays for the repeat check allocates,
and would be counted in every peak.
"""

from __future__ import annotations

# pylint: disable=protected-access,too-many-instance-attributes

import json
import os
import sys
import threading
import tracemalloc
from pathlib import Path

import numpy as np

from . import trace
from .sensitivity import _TOOL_IDS, _testing

ENV = "PYSAYME_PEAK"
FOCUS = ENV + "_FOCUS"
#: The input size, in bytes, of the call the survey ranked: a focus prefers one that size.
GIVEN = ENV + "_GIVEN"
#: Smallest excess, in bytes, a call is recorded with; smallest block or C peak reported.
MIN_BYTES = 1 << 20
BLOCK = 1 << 16
#: Frames tracemalloc keeps per allocation in a focus run.
FRAMES = 25
#: The share of a C call's peak a call inside it must reach to take the charge.
NESTED = 0.9
#: Lines reported per focus.
LINES = 6
_GENERATOR = 0x20 | 0x80 | 0x100 | 0x200  # generator, coroutine, async: they suspend
_MAIN = threading.main_thread().ident
#: Bound now: at interpreter exit a module's globals are cleared before its callbacks.
_ident = threading.get_ident


#: Members of a container or fields of an object counted, and how deep.
MEMBERS, DEPTH = 64, 2


def _nbytes(value) -> int | None:
    """The bytes of an array of any array-API library (numpy's, or a wrapper such as
    ``array_api_strict``'s), or None for anything else."""
    if isinstance(value, np.ndarray):
        return value.nbytes
    if not hasattr(value, "__array_namespace__"):
        return None
    size = getattr(value, "nbytes", None)
    if isinstance(size, int):
        return size
    inner = getattr(value, "_array", None)
    if isinstance(inner, np.ndarray):
        return inner.nbytes
    try:
        return int(value.size) * int(np.dtype(str(value.dtype)).itemsize)
    except (TypeError, ValueError, AttributeError):
        return 0


def _arrays(value, depth=0, seen=None) -> int:
    """The bytes of the arrays `value` holds: itself, the members of a tuple, list or dict,
    the fields of an object (``self`` holds the data a method works on), `DEPTH` levels
    down, each array once."""
    seen = set() if seen is None else seen
    size = _nbytes(value)
    if size is not None:
        if id(value) in seen:
            return 0
        seen.add(id(value))
        return size
    if depth >= DEPTH or value is None or isinstance(value, (str, bytes, int, float)):
        return 0
    if type(value) in (tuple, list):  # pylint: disable=unidiomatic-typecheck
        members = value[:MEMBERS]
    elif isinstance(value, dict):
        members = list(value.values())[:MEMBERS]
    else:
        fields = getattr(value, "__dict__", None)
        if not isinstance(fields, dict) or isinstance(value, type):
            return 0
        members = list(fields.values())[:MEMBERS]
    return sum(_arrays(one, depth + 1, seen) for one in members)


#: References to an array only a returning frame holds, as `_dying` counts them: the
#: frame's slot, the item tuple, the loop name and getrefcount's argument.
_SOLE = 4


def _dying(frame, value) -> int:
    """The bytes of the arrays only `frame`'s locals hold, which go with it: at the return
    event the frame is still alive. A view's buffer counts when only the view holds it.
    """
    out = 0
    for _, one in list(frame.f_locals.items()):
        if one is value or not isinstance(one, np.ndarray):
            continue
        if sys.getrefcount(one) != _SOLE:
            continue
        base = one.base
        if base is None:
            out += one.nbytes
        elif isinstance(base, np.ndarray) and sys.getrefcount(base) == 2:
            out += base.nbytes
        del base
    return out


def _given(code, frame) -> int:
    """The bytes of the arrays a call was handed, each once."""
    names = code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
    f_locals = frame.f_locals
    seen: set = set()
    return sum(_arrays(f_locals.get(n), 0, seen) for n in names)


def _site(name: str) -> str:
    """A file named as a dependency reads it: from its package directory on."""
    for marker in ("site-packages" + os.sep, "dist-packages" + os.sep):
        if marker in name:
            return name.split(marker, 1)[1]
    return os.path.relpath(name) if os.path.isabs(name) else name


class _Names:
    def __init__(self):
        self.base = trace.settings()["base"]
        self.files: dict = {}

    def project(self, filename: str) -> str:
        """The project-relative path of a project file that is no test, else ``""``."""
        rel = self.files.get(filename)
        if rel is None:
            rel = ""
            if trace._project(filename):
                rel = trace._relative(filename, self.base)
                rel = "" if _testing(rel) else rel
            self.files[filename] = rel
        return rel

    def line(self, filename: str, lineno: int) -> str:
        rel = self.project(filename)
        return f"{rel or _site(filename)}:{lineno}"


def _tool(name: str):
    for tool in _TOOL_IDS:
        try:
            sys.monitoring.use_tool_id(tool, name)
        except ValueError:
            continue
        return tool
    return None


def _free(tool) -> None:
    monitoring = sys.monitoring
    monitoring.set_events(tool, 0)
    for event in (
        monitoring.events.PY_START,
        monitoring.events.PY_RETURN,
        monitoring.events.PY_UNWIND,
        monitoring.events.CALL,
        monitoring.events.C_RETURN,
        monitoring.events.C_RAISE,
    ):
        monitoring.register_callback(tool, event, None)
    monitoring.free_tool_id(tool)


# -- tracemalloc, shared with the tests ----------------------------------------------------

#: The module's own functions, bound before a test can replace or wrap them.
_start, _stop = tracemalloc.start, tracemalloc.stop
_clear, _reset_peak = tracemalloc.clear_traces, tracemalloc.reset_peak
_is_tracing = tracemalloc.is_tracing


class Guard:
    """``tracemalloc`` while a watch traces, for the tests that use it themselves.

    - ``start()`` while tracing does nothing (as in CPython), and the matching ``stop()``
      keeps tracing: the test measured, and the watch goes on.
    - ``reset_peak()`` first folds the peak into the watch's open calls.
    - A ``stop()`` of tracing the test did not start, or ``clear_traces()``, ends it: the
      watch drops the calls open at the time, and tracing restarts at the next test.

    Each is noted against the test (`touched`), so a report can say which tests' numbers
    are partial. A stop the guard did not see (a name bound before it was installed) is
    found at the next project call and noted as ``stopped``."""

    NAMES = ("start", "stop", "clear_traces", "reset_peak")

    def __init__(self, watch):
        self.watch = watch
        self.nested = 0
        self.touched: dict = {}
        self.held: dict = {}

    def note(self, what: str) -> None:
        self.touched.setdefault(self.watch.scope, set()).add(what)

    def start(self, nframe: int = 1):
        if _is_tracing():
            self.nested += 1
            self.note("start (already tracing)")
            return None
        return _start(nframe)

    def stop(self):
        if self.nested:
            self.nested -= 1
            self.note("stop (kept tracing)")
            return None
        self.note("stop")
        self.watch.lost()
        return _stop()

    def clear_traces(self):
        self.note("clear_traces")
        self.watch.lost()
        return _clear()

    def reset_peak(self):
        self.note("reset_peak (folded)")
        self.watch.fold()
        return _reset_peak()

    def install(self) -> None:
        for name in self.NAMES:
            self.held[name] = getattr(tracemalloc, name)
            setattr(tracemalloc, name, getattr(self, name))

    def uninstall(self) -> None:
        for name, was in self.held.items():
            setattr(tracemalloc, name, was)
        self.held = {}

    def lines(self) -> list[dict]:
        return [
            {"kind": "tracemalloc", "test": test, "did": sorted(did)}
            for test, did in sorted(self.touched.items())
        ]


# -- the survey ------------------------------------------------------------------------------

#: Input sizes remembered per function, and first calls of one watched for a repeat.
SIZES, FIRSTS = 1024, 64
#: A first call is a one-time cost when a later call with as large an input held less than
#: this share of its excess.
ONCE = 0.5
RANKS = ("ratio", "bytes")


def _size(given, made) -> int:
    """What a call's memory is relative to: the larger of its array inputs and result."""
    return max(given, made, BLOCK)


class Survey:
    """Each project call's excess over the memory held at its start (main thread only).

    Per function, two calls are kept: the one that held the most beyond its inputs and
    result (``bytes``), and the one that held the most for their size (``ratio``). The
    first call with each input size is held back until the end: when a later call with an
    input at least as large held less than `ONCE` of it, and at least `ONCE` of the
    difference was still held when the first call returned, the first one paid a one-time
    cost (a cache filled, an FFT plan made, a module imported) and is left out, counted in
    ``once``. A later call that held less for its data, leaving nothing behind, is no
    evidence of one. A call that imported a module and left at least `ONCE` of its peak
    allocated paid for the import: it is left out as well."""

    def __init__(self, min_bytes=MIN_BYTES):
        self.names = _Names()
        self.min_bytes = min_bytes
        # [func, frame id, entry, inner, in, within, valid, modules at entry]
        self.stack: list = []
        self.funcs: dict = {}
        self.scope = "-"
        self.tool = None
        self.guard = Guard(self)
        self.tracing = True

    def _func(self, code) -> str:
        if code.co_flags & _GENERATOR:
            return ""
        rel = self.names.project(code.co_filename)
        return f"{rel}:{code.co_qualname}" if rel else ""

    def lost(self) -> None:
        """Tracing stopped or its traces were cleared: no open call can be measured."""
        for entry in self.stack:
            entry[6] = False

    def fold(self) -> None:
        """Before a test resets the peak: the innermost open call keeps it."""
        peak = tracemalloc.get_traced_memory()[1]
        if self.stack and peak > self.stack[-1][3]:
            self.stack[-1][3], self.stack[-1][5] = peak, None

    def started(self, code, _offset):
        if _ident() != _MAIN:
            return None
        func = self._func(code)
        if not func:
            return sys.monitoring.DISABLE
        tracing = _is_tracing()
        if not tracing and self.tracing:
            self.guard.note("stopped")
            self.lost()
        self.tracing = tracing
        frame = sys._getframe(1)
        given = _given(code, frame)
        current, peak = tracemalloc.get_traced_memory()
        if self.stack and peak > self.stack[-1][3]:
            self.stack[-1][3], self.stack[-1][5] = peak, None  # the parent's own
        _reset_peak()
        self.stack.append(
            [func, id(frame), current, current, given, None, tracing, len(sys.modules)]
        )
        return None

    def returned(self, code, _offset, value):
        if _ident() != _MAIN:
            return None
        func = self._func(code)
        if not func:
            return sys.monitoring.DISABLE
        frame = sys._getframe(1)
        while self.stack and self.stack[-1][1] != id(frame):
            self.stack.pop()  # a frame left without an event: forget it
        if not self.stack:
            return None
        _, _, entry, inner, given, within, valid, modules = self.stack.pop()
        current, peak = tracemalloc.get_traced_memory()
        if peak > inner:
            inner, within = peak, None
        if self.stack and inner > self.stack[-1][3]:
            self.stack[-1][3], self.stack[-1][5] = inner, func
        if valid and _is_tracing():
            imported = len(sys.modules) > modules
            held = (inner - entry, current - entry, frame, imported)
            self._record(func, held, given, value, within)
        return None

    def _record(self, func, held, given, value, within) -> None:
        """`held`: the excess, what was still held above the start at the return, the
        returning frame, and whether a module was imported during the call."""
        excess, after, frame, imported = held
        got = self.funcs.get(func)
        if got is not None:
            for first in got["firsts"]:
                if given >= first["given"]:
                    first["later"] = min(first["later"], excess)
        if excess < self.min_bytes:
            return
        if got is None:
            got = self.funcs[func] = {"calls": 0, "sizes": set(), "firsts": [],
                                      "by": dict.fromkeys(RANKS), "once": []}  # fmt: skip
        got["calls"] += 1
        made = _arrays(value)
        over = excess - max(given, made)
        call = {
            "over": over, "excess": excess, "given": given, "made": made,
            "ratio": over / _size(given, made), "within": within, "test": self.scope,
            "kept": after - made - _dying(frame, value),
        }  # fmt: skip
        if imported and call["kept"] >= ONCE * excess:
            got["once"].append([call["kept"], self.scope])  # an import's, kept for good
            return
        if given not in got["sizes"] and len(got["sizes"]) < SIZES:
            got["sizes"].add(given)
            if len(got["firsts"]) < FIRSTS:
                got["firsts"].append(
                    {"call": call, "given": given, "later": float("inf")}
                )
                return
        self._offer(got, call)

    def _offer(self, got, call) -> None:
        by = got["by"]
        if by["bytes"] is None or call["over"] > by["bytes"]["over"]:
            by["bytes"] = call
        if call["over"] >= self.min_bytes and (
            by["ratio"] is None or call["ratio"] > by["ratio"]["ratio"]
        ):
            by["ratio"] = call

    def lines(self) -> list[dict]:
        """One record a function: its kept calls, and the one-time costs left out."""
        out = []
        for func, got in self.funcs.items():
            for first in got["firsts"]:
                call = first["call"]
                drop = call["excess"] - first["later"]
                if drop > (1 - ONCE) * call["excess"] and call["kept"] >= ONCE * drop:
                    got["once"].append([drop, call["test"]])
                else:
                    self._offer(got, call)
            most = max(got["once"], default=[0, "-"])
            out.append(
                {"func": func, "calls": got["calls"], "by": got["by"],
                 "once": len(got["once"]), "once_bytes": most[0], "once_test": most[1]}
            )  # fmt: skip
        return out + self.guard.lines()

    def start(self) -> bool:
        self.tool = _tool("pysayme.peak")
        if self.tool is None:
            return False
        if not _is_tracing():
            _start(1)
        self.guard.install()
        monitoring = sys.monitoring
        events = monitoring.events
        monitoring.register_callback(self.tool, events.PY_START, self.started)
        monitoring.register_callback(self.tool, events.PY_RETURN, self.returned)
        monitoring.register_callback(self.tool, events.PY_UNWIND, self.unwound)
        monitoring.set_events(
            self.tool, events.PY_START | events.PY_RETURN | events.PY_UNWIND
        )
        monitoring.restart_events()
        return True

    def unwound(self, code, offset, _exc):
        # PY_UNWIND cannot be disabled: CPython would raise and drop the callback.
        self.returned(code, offset, None)

    def resume(self) -> None:
        """Between tests: tracing a test stopped starts again."""
        self.guard.nested = 0
        if not _is_tracing():
            _start(1)
        self.tracing = True

    def stop(self) -> None:
        self.guard.uninstall()
        if self.tool is not None:
            _free(self.tool)
            self.tool = None


# -- the focus -------------------------------------------------------------------------------


class Focus:
    """Every call made while `func` runs: the live blocks at its high-water mark and the
    peaks inside C calls, by line."""

    def __init__(self, func: str, min_bytes=BLOCK, given: int | None = None):
        self.func = func
        self.names = _Names()
        self.min_bytes = min_bytes
        self.given = given  # the input size the survey ranked, if it said
        self.depth = 0
        self.code = None
        self.sizes: set = set()
        #: The largest call by (input size the survey's, not the first at its size).
        self.pools: dict = {}
        self.outer = self.inner = None
        self.scope = "-"
        self.guard = Guard(self)
        self._reset()

    @property
    def best(self) -> dict | None:
        """The call to report: one of the survey's input size if any ran, and a repeat at
        its size (no one-time cost) before a first call."""
        return self.pools[max(self.pools)] if self.pools else None

    def _reset(self):
        self.entry = self.high = self.next = self.peak = 0
        self.snapshot = None
        self.calls: list = []  # [entry, inner peak, line, name, nested peak]
        self.c_peaks: dict = {}
        self.valid = True
        self.key = (False, False)

    def lost(self) -> None:
        self.valid = False

    def fold(self) -> None:
        peak = tracemalloc.get_traced_memory()[1]
        self.peak = max(self.peak, peak)
        if self.calls and peak > self.calls[-1][1]:
            self.calls[-1][1] = peak

    # tool A: the focus function's own entry and exit
    def started(self, code, _offset):
        rel = self.names.project(code.co_filename)
        if not rel or f"{rel}:{code.co_qualname}" != self.func:
            return sys.monitoring.DISABLE
        if _ident() != _MAIN:
            return None
        self.depth += 1
        if self.depth == 1:
            self.code = code
            self._reset()
            given = _given(code, sys._getframe(1))
            self.key = (given == self.given, given in self.sizes)
            self.sizes.add(given)
            self.valid = _is_tracing()
            self.entry, _ = tracemalloc.get_traced_memory()
            _reset_peak()
            self.high = self.entry
            self.next = self.entry + BLOCK
            events = sys.monitoring.events
            sys.monitoring.set_events(
                self.inner,
                events.CALL | events.C_RETURN | events.C_RAISE | events.PY_RETURN,
            )
        return None

    def returned(self, code, _offset, _value):
        rel = self.names.project(code.co_filename)
        if not rel or f"{rel}:{code.co_qualname}" != self.func:
            return sys.monitoring.DISABLE
        if _ident() != _MAIN or not self.depth:
            return None
        self.depth -= 1
        if not self.depth:
            sys.monitoring.set_events(self.inner, 0)
            self._watch()
            self.peak = max(self.peak, tracemalloc.get_traced_memory()[1])
            self._close()
        return None

    def unwound(self, code, offset, _exc):
        # PY_UNWIND cannot be disabled: CPython would raise and drop the callback.
        self.returned(code, offset, None)

    # tool B: everything while it runs
    def _watch(self):
        current = tracemalloc.get_traced_memory()[0]
        if current >= self.next:
            self.snapshot = None
            self.snapshot = tracemalloc.take_snapshot()
            self.high = tracemalloc.get_traced_memory()[0]
            self.next = self.high + max(BLOCK, (self.high - self.entry) // 4)

    def _caller(self):
        frame = sys._getframe(2)
        return self.names.line(frame.f_code.co_filename, frame.f_lineno)

    def called(self, _code, _offset, function, _arg):
        if _ident() != _MAIN:
            return None
        self._watch()
        if _python(function):
            return None  # a Python function: its own events follow
        current, peak = tracemalloc.get_traced_memory()
        self.peak = max(self.peak, peak)
        if self.calls and peak > self.calls[-1][1]:
            self.calls[-1][1] = peak
        _reset_peak()
        name = getattr(function, "__qualname__", None) or type(function).__name__
        self.calls.append([current, current, self._caller(), name, 0])
        return None

    def c_returned(self, _code, _offset, function, _arg):
        if _ident() != _MAIN or not self.calls:
            return None
        if _python(function):
            return None
        entry, inner_peak, line, name, nested = self.calls.pop()
        peak = max(inner_peak, tracemalloc.get_traced_memory()[1])
        self.peak = max(self.peak, peak)
        transient = peak - entry
        if self.calls:
            parent = self.calls[-1]
            parent[1] = max(parent[1], peak)
            parent[4] = max(parent[4], transient, nested)
        # A C call (a dispatcher, a class) whose peak a call inside it mostly reached is
        # charged to that inner call, the line that allocated.
        if transient >= self.min_bytes and nested < NESTED * transient:
            key = (line, name)
            self.c_peaks[key] = max(self.c_peaks.get(key, 0), transient)
        self._watch()
        return None

    def any_returned(self, _code, _offset, _value):
        if _ident() == _MAIN:
            self._watch()

    def _inside(self, frame) -> bool:
        code = self.code
        if frame.filename != code.co_filename:
            return False
        lines = [line for _, _, line in code.co_lines() if line is not None]
        return bool(lines) and min(lines) <= frame.lineno <= max(lines)

    def _close(self):
        excess = self.peak - self.entry
        held = self.pools.get(self.key)
        if not self.valid or not _is_tracing():
            self.snapshot = None
            return
        if held is not None and excess <= held["excess"]:
            return
        live: dict = {}
        if self.snapshot is not None:
            for stat in self.snapshot.statistics("traceback"):
                if stat.size < self.min_bytes:
                    continue
                frames = list(stat.traceback)  # oldest first
                if not any(self._inside(f) for f in frames):
                    continue  # held from before the call
                if frames[-1].filename == tracemalloc.__file__:
                    continue  # the snapshot's own
                mine = [f for f in frames if self.names.project(f.filename)]
                own = mine[-1] if mine else frames[-1]
                place = self.names.line(own.filename, own.lineno)
                deep = frames[-1]
                within = (
                    ""
                    if self.names.project(deep.filename)
                    else self.names.line(deep.filename, deep.lineno)
                )
                live[(place, within)] = live.get((place, within), 0) + stat.size
        self.pools[self.key] = {
            "func": self.func,
            "excess": excess,
            "repeat": self.key[1],
            "touched": sorted(self.guard.touched.get(self.scope, ())),
            "high": self.high - self.entry,
            "live": sorted(([*k, v] for k, v in live.items()), key=lambda t: -t[2])[
                :LINES
            ],
            "c_peaks": sorted(
                ([*k, v] for k, v in self.c_peaks.items()), key=lambda t: -t[2]
            )[:LINES],
        }
        self.snapshot = None

    def start(self) -> bool:
        self.outer, self.inner = _tool("pysayme.peak"), _tool("pysayme.peak-focus")
        if self.outer is None or self.inner is None:
            return False
        if _is_tracing():
            _stop()
        _start(FRAMES)
        self.guard.install()
        monitoring = sys.monitoring
        events = monitoring.events
        register = monitoring.register_callback
        register(self.outer, events.PY_START, self.started)
        register(self.outer, events.PY_RETURN, self.returned)
        register(self.outer, events.PY_UNWIND, self.unwound)
        register(self.inner, events.CALL, self.called)
        register(self.inner, events.C_RETURN, self.c_returned)
        register(self.inner, events.C_RAISE, self.c_returned)
        register(self.inner, events.PY_RETURN, self.any_returned)
        monitoring.set_events(
            self.outer, events.PY_START | events.PY_RETURN | events.PY_UNWIND
        )
        monitoring.restart_events()
        return True

    def resume(self) -> None:
        self.guard.nested = 0
        if not _is_tracing():
            _start(FRAMES)

    def stop(self) -> None:
        self.guard.uninstall()
        for tool in (self.outer, self.inner):
            if tool is not None:
                _free(tool)
        self.outer = self.inner = None


# -- the plugin ------------------------------------------------------------------------------


class Plugin:
    """The survey (records by function) or a focus, written at the session's end."""

    def __init__(self, path: str, focus: str | None, min_bytes: int, given=None):
        self.path = path
        self.watch = Focus(focus, given=given) if focus else Survey(min_bytes)

    def pytest_sessionstart(self, session):  # pylint: disable=unused-argument
        self.watch.start()

    def pytest_runtest_setup(self, item):
        self.watch.resume()
        self.watch.scope = item.nodeid

    def pytest_sessionfinish(self, session):  # pylint: disable=unused-argument
        self.watch.stop()
        if isinstance(self.watch, Survey):
            lines = self.watch.lines()
        else:
            best = self.watch.best
            lines = [best] if best else []
        with open(self.path, "a", encoding="utf-8") as out:
            out.writelines(json.dumps(one) + "\n" for one in lines)


def pytest_configure(config):
    path = os.environ.get(ENV)
    if path:
        min_bytes = int(os.environ.get(ENV + "_MIN_BYTES", MIN_BYTES))
        given = os.environ.get(GIVEN)
        plugin = Plugin(
            path, os.environ.get(FOCUS), min_bytes, int(given) if given else None
        )
        config.pluginmanager.register(plugin, "pysayme-peak")


# -- judging ---------------------------------------------------------------------------------


def read(path) -> list[dict]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def fold(records, by: str = "ratio") -> dict:
    """`func -> the call kept for ranking `by` (``ratio`` or ``bytes``)` across the
    survey's workers, with the function's calls and the one-time costs left out."""
    key = "over" if by == "bytes" else "ratio"
    out: dict = {}
    for r in records:
        if "func" not in r:
            continue
        got = out.setdefault(
            r["func"],
            {"func": r["func"], "calls": 0, "once": 0, "once_bytes": 0, "once_test": "-",
             "call": None},
        )  # fmt: skip
        got["calls"] += r["calls"]
        got["once"] += r.get("once", 0)
        if r.get("once_bytes", 0) > got["once_bytes"]:
            got["once_bytes"], got["once_test"] = r["once_bytes"], r["once_test"]
        call = r.get("by", {}).get(by)
        if call is not None and (got["call"] is None or call[key] > got["call"][key]):
            got["call"] = call
    return {
        func: {**got.pop("call"), **got} if got["call"] else got
        for func, got in out.items()
    }


def touched(records) -> list[dict]:
    """The tests that started, stopped, cleared or reset ``tracemalloc`` themselves."""
    return [r for r in records if r.get("kind") == "tracemalloc"]


def once(records, min_bytes: int = MIN_BYTES) -> list[dict]:
    """The functions whose first call at an input size held at least `min_bytes` more than
    a later one as large: one-time costs, left out of the ranking. The largest first."""
    rows = [
        r for r in fold(records).values() if r["once"] and r["once_bytes"] >= min_bytes
    ]
    return sorted(rows, key=lambda r: (-r["once_bytes"], r["func"]))


def _python(function) -> bool:
    """Whether a callable runs Python code of its own: a function, a method, or a C
    wrapper of one (``functools.lru_cache``, ``functools.wraps``)."""
    inner = getattr(function, "__func__", function)
    return hasattr(inner, "__code__") or hasattr(inner, "__wrapped__")


def _deepest(func, folded) -> str:
    """The function a call's peak was reached inside, following ``within`` down."""
    seen = {func}
    while True:
        within = (folded.get(func) or {}).get("within")
        if not within or within in seen or within not in folded:
            return func
        seen.add(within)
        func = within


def ranked(
    records, top: int, min_bytes: int = MIN_BYTES, by: str = "ratio"
) -> list[dict]:
    """The calls that held the most beyond their inputs and results, at least `min_bytes`
    over: for their size (``over`` over the larger of the inputs and result) by default,
    in bytes with `by` ``bytes``. A call whose peak was reached inside a callee is that
    callee's peak: it is listed under the callee (``callers``), not ranked apart. One-time
    costs (`Survey`) are left out."""
    folded = {f: r for f, r in fold(records, by).items() if "over" in r}
    callers: dict = {}
    for func, row in folded.items():
        if row.get("within"):
            callers.setdefault(_deepest(func, folded), []).append(func)
    rows = [
        {**r, "callers": sorted(callers.get(r["func"], ()))}
        for r in folded.values()
        if r["over"] >= min_bytes and not r.get("within")
    ]
    key = "over" if by == "bytes" else "ratio"
    rows.sort(key=lambda r: (-r[key], r["func"]))
    return rows[:top] if top else rows


def mb(n):
    return f"{n / 1e6:.1f} MB" if abs(n) >= 1e5 else f"{n / 1e3:.0f} kB"


def report(row: dict, focus: dict | None) -> list[str]:
    """The lines of one ranked call, with its focus if it ran."""
    within = f", reached inside {row['within']}" if row.get("within") else ""
    out = [
        f"{row['func']}: held {mb(row['excess'])} above its start, {mb(row['over'])} "
        f"beyond its inputs ({mb(row['given'])}) and result ({mb(row['made'])}), "
        f"{row['ratio']:.1f}x the larger{within} ({row['calls']} "
        f"call{'s' if row['calls'] != 1 else ''} over the floor; this one in "
        f"{row['test']})"
    ]
    if row.get("once"):
        out.append(
            f"    left out: {row['once']} one-time cost{'s' if row['once'] != 1 else ''} "
            f"(a first call at its input size, up to {mb(row['once_bytes'])} more than "
            "a later one as large)"
        )
    if row.get("callers"):
        names = ", ".join(row["callers"][:LINES])
        more = len(row["callers"]) - LINES
        out.append(
            f"    also the peak of: {names}" + (f" (+{more})" if more > 0 else "")
        )
    if focus:
        if not focus.get("repeat", True):
            out.append(
                "    focus: the test made no second call at this size; one-time costs "
                "may be in it"
            )
        if focus.get("touched"):
            out.append(
                f"    focus test touched tracemalloc: {', '.join(focus['touched'])}"
            )
        for place, deep, size in focus["live"]:
            via = f" -> {deep}" if deep else ""
            out.append(f"    live at the peak: {place}{via}: {mb(size)}")
        for line, name, size in focus["c_peaks"]:
            out.append(f"    peak inside {name}, called at {line}: +{mb(size)}")
    return out
