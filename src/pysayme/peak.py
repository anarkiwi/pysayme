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

# pylint: disable=too-many-instance-attributes

import json
import os
import sys
import sysconfig
import threading
import tracemalloc
import types
from pathlib import Path

import numpy as np

from . import arraylike, churn, trace, workers
from .arraylike import isa
from .churn import mb
from .trace import SOLE as _SOLE
from .trace import SOLE_BASE as _SOLE_BASE

#: The caller's frame, cheaply (monitoring callbacks run on every project call).
_frame = sys._getframe  # pylint: disable=protected-access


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


def _arrays(value, depth=0, seen=None) -> int:
    """The bytes of the arrays `value` holds: itself, the members of a tuple, list or dict,
    the fields of an object (``self`` holds the data a method works on), `DEPTH` levels
    down, each array once."""
    seen = set() if seen is None else seen
    size = arraylike.nbytes(value)
    if size is not None:
        if id(value) in seen:
            return 0
        seen.add(id(value))
        return size
    if depth >= DEPTH or value is None or isa(value, (str, bytes, int, float)):
        return 0
    if type(value) in (tuple, list):  # pylint: disable=unidiomatic-typecheck
        members = value[:MEMBERS]
    elif type(value) is dict:  # pylint: disable=unidiomatic-typecheck
        members = list(value.values())[:MEMBERS]
    else:
        fields = arraylike.fields(value)
        if fields is None:
            return 0
        members = list(fields.values())[:MEMBERS]
    return sum(_arrays(one, depth + 1, seen) for one in members)


def _dying(frame, value) -> int:
    """The bytes of the arrays only `frame`'s locals hold, which go with it: at the return
    event the frame is still alive. A view's buffer counts when only the view holds it.
    The parameters never count: what the call was handed existed before it started, so it
    is no part of what the call grew, even when (a temporary, on 3.14) it dies too.
    """
    code = frame.f_code
    params = code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
    out = 0
    for name, one in list(frame.f_locals.items()):
        if one is value or name in params or not isa(one, np.ndarray):
            continue
        if sys.getrefcount(one) != _SOLE:
            continue
        base = one.base
        if base is None:
            out += one.nbytes
        elif isa(base, np.ndarray) and sys.getrefcount(base) == _SOLE_BASE:
            out += base.nbytes
        del base
    return out


def _given(code, frame) -> int:
    """The bytes of the arrays a call was handed, each once."""
    names = code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
    f_locals = frame.f_locals
    seen: set = set()
    return sum(_arrays(f_locals.get(n), 0, seen) for n in names)


_STDLIB = {
    os.path.join(os.path.realpath(sysconfig.get_paths()[k]), "")
    for k in ("stdlib", "platstdlib")
}


def _site(name: str) -> str:
    """A file named as a dependency reads it: from its package directory on, or from the
    standard library's directory on (``ast.py``, ``email/feedparser.py``)."""
    for marker in ("site-packages" + os.sep, "dist-packages" + os.sep):
        if marker in name:
            return name.split(marker, 1)[1]
    if not os.path.isabs(name):
        return name
    real = os.path.realpath(name)
    for lib in _STDLIB:
        if real.startswith(lib):
            return real[len(lib) :]
    return os.path.relpath(name)


class _Names:
    def __init__(self):
        self.base = trace.settings()["base"]
        self.files: dict = {}

    def project(self, filename: str) -> str:
        """The project-relative path of a project file that is no test, else ``""``: a
        file under ``[tool.pysayme]`` ``roots`` and in no ``exclude`` (`trace.in_scope`).
        """
        rel = self.files.get(filename)
        if rel is None:
            rel = ""
            if trace.project_file(filename):
                rel = trace.relative(filename, self.base)
                rel = "" if trace.testing(rel) or not trace.in_scope(rel) else rel
            self.files[filename] = rel
        return rel

    def line(self, filename: str, lineno: int) -> str:
        rel = self.project(filename)
        return f"{rel or _site(filename)}:{lineno}"


# -- tracemalloc, shared with the tests ----------------------------------------------------

#: The module's own functions, bound before a test can replace or wrap them.
_start, _stop = tracemalloc.start, tracemalloc.stop
_clear, _reset_peak = tracemalloc.clear_traces, tracemalloc.reset_peak
_is_tracing, _traced = tracemalloc.is_tracing, tracemalloc.get_traced_memory


class Guard:
    """``tracemalloc`` while a watch traces, for the tests that use it themselves. Every
    watch that keeps ``tracemalloc`` running (the peak survey and focus, the copies backend)
    installs one.

    - ``start()`` while tracing does not restart it (as in CPython), and the matching
      ``stop()`` keeps tracing: the test measured, and the watch goes on. In between, the
      test sees its own numbers: ``get_traced_memory()`` is counted from the ``start()``
      (``current`` less what was traced then, ``peak`` the most held since, every peak the
      watch reset on its way included), as a ``start()`` of its own would have counted.
    - ``reset_peak()`` first folds the peak into the watch's open calls.
    - A ``stop()`` of tracing the test did not start, or ``clear_traces()``, ends it: the
      watch drops the calls open at the time, and tracing restarts at the next test.

    Each is noted against the test (`touched`), so a report can say which tests' numbers
    are partial. A stop the guard did not see (a name bound before it was installed) is
    found at the next project call and noted as ``stopped``. The watch resets the peak
    through `reset`, so the test's peak keeps what each reset dropped."""

    NAMES = ("start", "stop", "clear_traces", "reset_peak", "get_traced_memory")

    def __init__(self, watch):
        self.watch = watch
        self.nested = 0
        self.base = self.high = 0  # traced at the test's start(), and its peak since
        self.touched: dict = {}
        self.held: dict = {}

    def note(self, what: str) -> None:
        self.touched.setdefault(self.watch.scope, set()).add(what)

    def reset(self, peak=None) -> None:
        """Reset the peak for the watch: a test measuring keeps `peak` (read now if
        None) as its own."""
        if self.nested:
            self.high = max(self.high, _traced()[1] if peak is None else peak)
        _reset_peak()

    def start(self, nframe: int = 1):
        if _is_tracing():
            if not self.nested:
                self.watch.fold()
                _reset_peak()
                self.base = self.high = _traced()[0]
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
        if self.nested:
            self.base = self.high = 0
        return _clear()

    def reset_peak(self):
        self.note("reset_peak (folded)")
        self.watch.fold()
        _reset_peak()
        if self.nested:
            self.high = _traced()[0]

    def get_traced_memory(self):
        current, peak = _traced()
        if not self.nested:
            return current, peak
        return max(current - self.base, 0), max(peak, self.high) - self.base

    def resume(self) -> None:
        """Between tests: a test's unmatched ``start()`` is forgotten."""
        self.nested = 0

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


class Survey:
    """Each project call's excess over the memory held at its start (main thread only),
    written as facts (`pysayme.churn`): per function and input size, histograms of every
    call over the floor, and the call records `churn.CAPS` keeps, each with what a policy
    needs to judge it (``first_at_size`` and the least excess a later call as large held,
    ``imported``, ``kept``, ``within``). Nothing is ranked or left out here: that is a
    policy's (`pysayme.policy`)."""

    def __init__(self, min_bytes=MIN_BYTES):
        self.names = _Names()
        self.min_bytes = min_bytes
        # [func, frame id, entry, inner, in, within, valid, modules at entry]
        self.stack: list = []
        self.facts = churn.Recorder(min_bytes)
        self.scope = "-"
        self.tool = None
        self.guard = Guard(self)
        self.tracing = True

    def _func(self, code) -> str:
        if code.co_flags & _GENERATOR or trace.accessor(code):
            return ""
        rel = self.names.project(code.co_filename)
        return f"{rel}:{code.co_qualname}" if rel else ""

    def lost(self) -> None:
        """Tracing stopped or its traces were cleared: no open call can be measured."""
        for entry in self.stack:
            entry[6] = False

    def fold(self) -> None:
        """Before a test resets the peak: the innermost open call keeps it."""
        self._charge(_traced()[1], None)

    def _charge(self, peak, within) -> None:
        """The innermost open call reached `peak`: its own (`within` None) or inside the
        callee `within`, if that is higher than it had."""
        if self.stack and peak > self.stack[-1][3]:
            self.stack[-1][3], self.stack[-1][5] = peak, within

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
        frame = _frame(1)
        given = _given(code, frame)
        current, peak = _traced()
        self._charge(peak, None)  # the parent's own
        self.guard.reset(peak)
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
        frame = _frame(1)
        while self.stack and self.stack[-1][1] != id(frame):
            self.stack.pop()  # a frame left without an event: forget it
        if not self.stack:
            return None
        _, _, entry, inner, given, within, valid, modules = self.stack.pop()
        current, peak = _traced()
        if peak > inner:
            inner, within = peak, None
        self._charge(inner, func)
        if valid and _is_tracing():
            imported = len(sys.modules) > modules
            held = (inner - entry, current - entry, frame, imported)
            self._record(func, held, given, value, within)
            # The record's own allocations, made while the call's locals are still alive,
            # would raise the caller's high-water mark above the call's peak: they are
            # charged to the call's, so a caller whose peak was this call's still says so.
            grown = _traced()[0] - current
            if self.stack and grown > 0:
                parent = self.stack[-1]
                if parent[5] == func:
                    parent[3] = max(parent[3], inner + grown)
            self.guard.reset()
        return None

    def _record(self, func, held, given, value, within) -> None:
        """`held`: the excess, what was still held above the start at the return, the
        returning frame, and whether a module was imported during the call."""
        excess, after, frame, imported = held
        self.facts.later(func, given, excess)
        if excess < self.min_bytes:
            return
        made = _arrays(value)
        self.facts.add(
            {"func": func, "test": self.scope, "excess": excess,
             "over": excess - max(given, made), "given": given, "made": made,
             "kept": after - made - _dying(frame, value), "within": within,
             "imported": imported}
        )  # fmt: skip

    def lines(self) -> list[dict]:
        """The facts records of this process: a ``run`` header, then the rest."""
        from . import __version__  # pylint: disable=import-outside-toplevel

        return self.facts.lines(__version__, self.guard.lines())

    def start(self) -> bool:
        self.tool = trace.claim_tool("pysayme.peak")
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
        self.guard.resume()
        if not _is_tracing():
            _start(1)
        self.tracing = True

    def stop(self) -> None:
        self.guard.uninstall()
        trace.release_tool(self.tool)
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
        self._raise(_traced()[1])

    def _raise(self, peak) -> None:
        """The watched call, and the C call open inside it, reached `peak`."""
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
            given = _given(code, _frame(1))
            self.key = (given == self.given, given in self.sizes)
            self.sizes.add(given)
            self.valid = _is_tracing()
            self.entry, _ = _traced()
            self.guard.reset()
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
            self.peak = max(self.peak, _traced()[1])
            self._close()
        return None

    def unwound(self, code, offset, _exc):
        # PY_UNWIND cannot be disabled: CPython would raise and drop the callback.
        self.returned(code, offset, None)

    # tool B: everything while it runs
    def _watch(self):
        current = _traced()[0]
        if current >= self.next:
            self.snapshot = None
            self.snapshot = tracemalloc.take_snapshot()
            self.high = _traced()[0]
            self.next = self.high + max(BLOCK, (self.high - self.entry) // 4)

    def _caller(self):
        frame = _frame(2)
        return self.names.line(frame.f_code.co_filename, frame.f_lineno)

    def called(self, _code, _offset, function, _arg):
        if _ident() != _MAIN:
            return None
        self._watch()
        if _python(function):
            return None  # a Python function: its own events follow
        current, peak = _traced()
        self._raise(peak)
        self.guard.reset(peak)
        name = arraylike.static(function, "__qualname__") or type(function).__name__
        self.calls.append([current, current, self._caller(), name, 0])
        return None

    def c_returned(self, _code, _offset, function, _arg):
        if _ident() != _MAIN or not self.calls:
            return None
        if _python(function):
            return None
        entry, inner_peak, line, name, nested = self.calls.pop()
        peak = max(inner_peak, _traced()[1])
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
        keys: dict = {}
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
                keys.setdefault(place, churn.line_key(own.filename, own.lineno, place))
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
        shown = {place for place, _, _ in self.pools[self.key]["live"]}
        self.pools[self.key]["keys"] = {p: k for p, k in keys.items() if p in shown}
        self.snapshot = None

    def start(self) -> bool:
        self.outer = trace.claim_tool("pysayme.peak")
        self.inner = trace.claim_tool("pysayme.peak-focus")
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
        self.guard.resume()
        if not _is_tracing():
            _start(FRAMES)

    def stop(self) -> None:
        self.guard.uninstall()
        for tool in (self.outer, self.inner):
            trace.release_tool(tool)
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
        churn.append(self.path, lines)


def pytest_configure(config):
    path = os.environ.get(ENV)
    if path:
        min_bytes = int(os.environ.get(ENV + "_MIN_BYTES", MIN_BYTES))
        given = os.environ.get(GIVEN)
        plugin = Plugin(
            path, os.environ.get(FOCUS), min_bytes, int(given) if given else None
        )
        config.pluginmanager.register(plugin, "pysayme-peak")
        if isinstance(plugin.watch, Survey):  # a focus measures this process alone
            workers.register(config, churn.BACKEND, path, min_bytes, plugin.watch)


def _renew(watch: Survey, test: str) -> None:
    watch.facts = churn.Recorder(watch.min_bytes)
    watch.scope = test


@workers.collector(churn.BACKEND)
def child(spec: dict, held):
    """A worker's survey (`pysayme.workers`)."""
    held = held if isinstance(held, Survey) else None
    return workers.watched(
        spec, held, lambda: Survey(spec["floor"]), _renew, Survey.lines
    )


# -- judging ---------------------------------------------------------------------------------


def read(path) -> list[dict]:
    """The JSON records of a file, one per line; none if it cannot be read."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _python(function) -> bool:
    """Whether a callable runs Python code of its own: a function, a method, or a C
    wrapper of one (``functools.lru_cache``, ``functools.wraps``). Read from its type and
    fields: a project object's attribute hooks are not run."""
    inner = function.__func__ if isa(function, types.MethodType) else function
    return isa(inner, types.FunctionType) or (
        arraylike.static(inner, "__wrapped__") is not None
    )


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
