"""Per-invocation peak memory of project functions, and the lines that hold it.

Two passes over the test suite, both with ``tracemalloc`` (numpy reports its buffers to it):

1. **Survey** (``PYSAYME_PEAK=<records>``): ``sys.monitoring`` numbers each project call
   and keeps, per call, the most memory held above what was held at its start (its
   ``excess``), with the bytes of its array arguments and of the arrays it returned. A
   nested call keeps its own peak: ``reset_peak`` at each entry, and the parent folds the
   peak it had reached and each child's into its own. Per function the call with the most
   ``over`` (``excess - max(in, out)``, what it held beyond its inputs and its result) is
   kept, with the test it ran in and the callee the peak was reached inside, if any.
2. **Focus** (``PYSAYME_PEAK_FOCUS=<func>``), one test at a time: while the function runs,
   every call is watched. At each new high-water mark a snapshot (25 frames) is taken; the
   last one, near the peak, gives the live blocks the call made, by the project line and
   the line inside the dependency that allocated them. The peak inside each C call
   (memory a numpy or LAPACK routine allocates and frees before it returns) is charged to
   the Python line that made the call, the dependency's own line when a library made it.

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


def _arrays(value, depth=0):
    if isinstance(value, np.ndarray):
        return value.nbytes
    if depth < 2 and type(value) in (
        tuple,
        list,
    ):  # pylint: disable=unidiomatic-typecheck
        return sum(_arrays(one, depth + 1) for one in value[:64])
    if depth < 2 and isinstance(value, dict):
        return sum(_arrays(one, depth + 1) for one in list(value.values())[:64])
    return 0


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


# -- the survey ------------------------------------------------------------------------------


class Survey:
    """Each project call's excess over the memory held at its start (main thread only)."""

    def __init__(self, min_bytes=MIN_BYTES):
        self.names = _Names()
        self.min_bytes = min_bytes
        self.stack: list = []  # [func, frame id, entry, inner peak, in bytes, within]
        self.records: dict = {}
        self.scope = "-"
        self.tool = None

    def _func(self, code) -> str:
        if code.co_flags & _GENERATOR:
            return ""
        rel = self.names.project(code.co_filename)
        return f"{rel}:{code.co_qualname}" if rel else ""

    def started(self, code, _offset):
        if _ident() != _MAIN:
            return None
        func = self._func(code)
        if not func:
            return sys.monitoring.DISABLE
        frame = sys._getframe(1)
        current, peak = tracemalloc.get_traced_memory()
        if self.stack and peak > self.stack[-1][3]:
            self.stack[-1][3], self.stack[-1][5] = peak, None  # the parent's own
        tracemalloc.reset_peak()
        names = code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
        f_locals = frame.f_locals
        given = sum(_arrays(f_locals.get(n)) for n in names)
        self.stack.append([func, id(frame), current, current, given, None])
        return None

    def returned(self, code, _offset, value):
        if _ident() != _MAIN:
            return None
        func = self._func(code)
        if not func:
            return sys.monitoring.DISABLE
        frame = id(sys._getframe(1))
        while self.stack and self.stack[-1][1] != frame:
            self.stack.pop()  # a frame left without an event: forget it
        if not self.stack:
            return None
        _, _, entry, inner, given, within = self.stack.pop()
        peak = tracemalloc.get_traced_memory()[1]
        if peak > inner:
            inner, within = peak, None
        if self.stack and inner > self.stack[-1][3]:
            self.stack[-1][3], self.stack[-1][5] = inner, func
        excess = inner - entry
        if excess >= self.min_bytes:
            made = _arrays(value)
            over = excess - max(given, made)
            got = self.records.get(func)
            if got is None:
                got = self.records[func] = {"calls": 0, "over": -1}
            got["calls"] += 1
            if over > got["over"]:
                got.update(
                    over=over, excess=excess, given=given, made=made,
                    within=within, test=self.scope,
                )  # fmt: skip
        return None

    def unwound(self, code, offset, _exc):
        # PY_UNWIND cannot be disabled: CPython would raise and drop the callback.
        self.returned(code, offset, None)

    def start(self) -> bool:
        self.tool = _tool("pysayme.peak")
        if self.tool is None:
            return False
        if not tracemalloc.is_tracing():
            tracemalloc.start(1)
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

    def stop(self) -> None:
        if self.tool is not None:
            _free(self.tool)
            self.tool = None


# -- the focus -------------------------------------------------------------------------------


class Focus:
    """Every call made while `func` runs: the live blocks at its high-water mark and the
    peaks inside C calls, by line."""

    def __init__(self, func: str, min_bytes=BLOCK):
        self.func = func
        self.names = _Names()
        self.min_bytes = min_bytes
        self.depth = 0
        self.code = None
        self.best: dict | None = None
        self.outer = self.inner = None
        self._reset()

    def _reset(self):
        self.entry = self.high = self.next = self.peak = 0
        self.snapshot = None
        self.calls: list = []  # [entry, inner peak, line, name, nested peak]
        self.c_peaks: dict = {}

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
            self.entry, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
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
        tracemalloc.reset_peak()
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
        if self.best is not None and excess <= self.best["excess"]:
            return
        live: dict = {}
        if self.snapshot is not None:
            for stat in self.snapshot.statistics("traceback"):
                if stat.size < self.min_bytes:
                    continue
                frames = list(stat.traceback)  # oldest first
                if not any(self._inside(f) for f in frames):
                    continue  # held from before the call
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
        self.best = {
            "func": self.func,
            "excess": excess,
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
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        tracemalloc.start(FRAMES)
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

    def stop(self) -> None:
        for tool in (self.outer, self.inner):
            if tool is not None:
                _free(tool)
        self.outer = self.inner = None


# -- the plugin ------------------------------------------------------------------------------


class Plugin:
    """The survey (records by function) or a focus, written at the session's end."""

    def __init__(self, path: str, focus: str | None, min_bytes: int):
        self.path = path
        self.watch = Focus(focus) if focus else Survey(min_bytes)

    def pytest_sessionstart(self, session):  # pylint: disable=unused-argument
        self.watch.start()

    def pytest_runtest_setup(self, item):
        if isinstance(self.watch, Survey):
            self.watch.scope = item.nodeid

    def pytest_sessionfinish(self, session):  # pylint: disable=unused-argument
        self.watch.stop()
        if isinstance(self.watch, Survey):
            lines = [{"func": f, **got} for f, got in self.watch.records.items()]
        else:
            lines = [self.watch.best] if self.watch.best else []
        with open(self.path, "a", encoding="utf-8") as out:
            out.writelines(json.dumps(one) + "\n" for one in lines)


def pytest_configure(config):
    path = os.environ.get(ENV)
    if path:
        min_bytes = int(os.environ.get(ENV + "_MIN_BYTES", MIN_BYTES))
        plugin = Plugin(path, os.environ.get(FOCUS), min_bytes)
        config.pluginmanager.register(plugin, "pysayme-peak")


# -- judging ---------------------------------------------------------------------------------


def read(path) -> list[dict]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def fold(records) -> dict:
    """`func -> the call with the most over` across the survey's workers."""
    out: dict = {}
    for r in records:
        got = out.get(r["func"])
        if got is None or r["over"] > got["over"]:
            calls = r["calls"] + (got["calls"] if got else 0)
            out[r["func"]] = {**r, "calls": calls}
        else:
            got["calls"] += r["calls"]
    return out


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


def ranked(records, top: int, min_bytes: int = MIN_BYTES) -> list[dict]:
    """The calls that held the most beyond their inputs and results, the largest first,
    at least `min_bytes` over. A call whose peak was reached inside a callee is that
    callee's peak: it is listed under the callee (``callers``), not ranked apart."""
    folded = fold(records)
    callers: dict = {}
    for func, row in folded.items():
        if row.get("within"):
            callers.setdefault(_deepest(func, folded), []).append(func)
    rows = [
        {**r, "callers": sorted(callers.get(r["func"], ()))}
        for r in folded.values()
        if r["over"] >= min_bytes and not r.get("within")
    ]
    rows.sort(key=lambda r: (-r["over"], r["func"]))
    return rows[:top] if top else rows


def _mb(n):
    return f"{n / 1e6:.1f} MB" if abs(n) >= 1e5 else f"{n / 1e3:.0f} kB"


def report(row: dict, focus: dict | None) -> list[str]:
    """The lines of one ranked call, with its focus if it ran."""
    within = f", reached inside {row['within']}" if row.get("within") else ""
    out = [
        f"{row['func']}: held {_mb(row['excess'])} above its start, {_mb(row['over'])} "
        f"beyond its inputs ({_mb(row['given'])}) and result ({_mb(row['made'])}){within} "
        f"({row['calls']} call{'s' if row['calls'] != 1 else ''} over the floor; this "
        f"one in {row['test']})"
    ]
    if row.get("callers"):
        names = ", ".join(row["callers"][:LINES])
        more = len(row["callers"]) - LINES
        out.append(
            f"    also the peak of: {names}" + (f" (+{more})" if more > 0 else "")
        )
    if focus:
        for place, deep, size in focus["live"]:
            via = f" -> {deep}" if deep else ""
            out.append(f"    live at the peak: {place}{via}: {_mb(size)}")
        for line, name, size in focus["c_peaks"]:
            out.append(f"    peak inside {name}, called at {line}: +{_mb(size)}")
    return out
