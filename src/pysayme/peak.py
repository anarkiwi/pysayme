"""Survey and focus of project calls with tracemalloc (docs/efficiency/focus.md).

Survey tracks nested peaks on the main thread. Each entry resets the peak and
charges the caller for its allocations so far. Each return folds the callee's
peak back into the caller's. The facts include array argument and result bytes,
startup context, and the highest nested call. Policy ranks those facts.

Focus watches a single function, retaining a geometrically sampled snapshot and
the transient peaks of C calls. The CLI requests an atomic checkpoint during
this rerun so a terminated process can still contribute observations.
"""

from __future__ import annotations

# pylint: disable=too-many-instance-attributes

import ast
import functools
import json
import linecache
import os
import sys
import threading
import tracemalloc
import types
import weakref

import numpy as np

from . import (
    arraylike,
    backend,
    churn,
    guard,
    naming,
    policy,
    runtime,
    trace,
)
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
CHECKPOINT = ENV + "_CHECKPOINT"
#: Smallest excess, in bytes, a call is recorded with; smallest block or C peak reported.
MIN_BYTES = policy.MIN_BYTES
BLOCK = 1 << 16
#: Frames tracemalloc keeps per allocation in a focus run.
FRAMES = 25
#: The share of a C call's peak a call inside it must reach to take the charge.
NESTED = 0.9
#: Lines reported per focus.
LINES = 6
#: C returns between RSS reads during a focus.
RSS_INTERVAL = 256
RSS_ABSENT = "absent"
_MAIN = naming.MAIN
#: Bound now: at interpreter exit a module's globals are cleared before its callbacks.
_ident = threading.get_ident


#: Members of a container or fields of an object counted, and how deep.
MEMBERS, DEPTH = 64, 2
ARRAY_SAMPLE = 64


def _held_arrays(value, found, seen, depth=0):
    """Append distinct arrays reachable through the same bounded members as `_arrays`."""
    ident = id(value)
    if ident in seen:
        return
    seen.add(ident)
    if isa(value, np.ndarray):
        found.append(value)
        return
    if depth >= DEPTH or value is None or isa(value, (str, bytes, int, float)):
        return
    if type(value) in (tuple, list):  # pylint: disable=unidiomatic-typecheck
        members = value[:MEMBERS]
    elif type(value) is dict:  # pylint: disable=unidiomatic-typecheck
        members = list(value.values())[:MEMBERS]
    else:
        fields = arraylike.fields(value)
        if fields is None:
            return
        members = list(fields.values())[:MEMBERS]
    for member in members:
        _held_arrays(member, found, seen, depth + 1)


@functools.lru_cache(maxsize=128)
def _repeat_sites(filename):
    """Source lines that build owners with ``repeat(arange(...), counts)``."""
    try:
        tree = ast.parse("".join(linecache.getlines(filename)), filename)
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


def _smallest_dtype(lo, hi, dtype):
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


def _packed_fields(arrays):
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
    params = naming.parameters(frame.f_code)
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
    f_locals = frame.f_locals
    seen: set = set()
    return sum(_arrays(f_locals.get(n), 0, seen) for n in naming.parameters(code))


#: How the facts name files, functions and lines (`pysayme.naming`).
_site = naming.dependency


#: ``tracemalloc``'s own functions (`pysayme.guard`), bound before a test can replace them.
_is_tracing, _traced = guard.is_tracing, guard.traced


# -- the survey ------------------------------------------------------------------------------


_JIT = "<jit>"


class Survey(guard.Traced):
    """Each project call's excess over the memory held at its start (main thread only),
    written as facts (`pysayme.churn`): per function and input size, histograms of every
    call over the floor, and the call records `churn.CAPS` keeps, each with what a policy
    needs to judge it (``first_at_size`` and the least excess a later call as large held,
    ``imported``, ``kept``, ``within``). Nothing is ranked or left out here: that is a
    policy's (`pysayme.policy`)."""

    def __init__(self, min_bytes=MIN_BYTES):
        super().__init__()
        self.names = naming.Names()
        self.min_bytes = min_bytes
        # [func, frame id, entry, inner, in, within, valid, modules at entry, startup]
        self.stack: list = []
        self.facts = churn.Recorder(min_bytes)
        self.scope = "-"
        self.tool = None
        self.tracing = True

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

    def _name(self, code, frame):
        compiler = naming.COMPILERS.get(code.co_name)
        if compiler and frame.f_globals.get("__name__") == compiler:
            return _JIT
        return self.names.watched(code)

    def started(self, code, _offset):
        if _ident() != _MAIN:
            return None
        frame = _frame(1)
        func = self._name(code, frame)
        if not func:
            return sys.monitoring.DISABLE
        tracing = _is_tracing()
        if not tracing and self.tracing:
            self.guard.note("stopped")
            self.lost()
        self.tracing = tracing
        startup = self.stack[-1][8] if self.stack else None
        if func == _JIT:
            startup = "jit"
        elif code.co_name == "<module>":
            startup = "import"
        given = 0 if func == _JIT else _given(code, frame)
        current, peak = _traced()
        self._charge(peak, None)  # the parent's own
        self.guard.reset(peak)
        self.stack.append(
            [func, id(frame), current, current, given, None, tracing, len(sys.modules), startup]
        )  # fmt: skip
        return None

    def returned(self, code, _offset, value, frame=None):
        """`frame`: the frame that returned, the caller's when not given."""
        if _ident() != _MAIN:
            return None
        if frame is None:
            frame = _frame(1)
        func = self._name(code, frame)
        if not func:
            return sys.monitoring.DISABLE
        while self.stack and self.stack[-1][1] != id(frame):
            self.stack.pop()  # a frame left without an event: forget it
        if not self.stack:
            return None
        _, _, entry, inner, given, within, valid, modules, startup = self.stack.pop()
        current, peak = _traced()
        if peak > inner:
            inner, within = peak, None
        self._charge(inner, func)
        if valid and _is_tracing() and func != _JIT:
            imported = len(sys.modules) > modules
            if within == _JIT:
                startup, within = "jit", None
            elif within and within.endswith(":<module>"):
                startup = "import"
            held = (inner - entry, current - entry, frame, imported, startup)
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
        excess, after, frame, imported, startup = held
        self.facts.later(func, given, excess)
        if excess < self.min_bytes:
            return
        made = _arrays(value)
        self.facts.add(
            {"func": func, "test": self.scope, "excess": excess,
             "over": excess - max(given, made), "given": given, "made": made,
             "kept": after - made - _dying(frame, value), "within": within,
             "imported": imported, "startup": startup}
        )  # fmt: skip

    def records(self) -> list[dict]:
        """The facts records of this process: a ``run`` header, then the rest."""
        return self.facts.records(self.guard.lines())

    def start(self) -> bool:
        events = sys.monitoring.events
        self.tool = trace.watch(
            "pysayme.peak",
            {events.PY_START: self.started, events.PY_RETURN: self.returned,
             events.PY_UNWIND: self.unwound},
        )  # fmt: skip
        if self.tool is None:
            return False
        self.trace()
        return True

    def unwound(self, code, offset, _exc):
        # PY_UNWIND cannot be disabled: CPython would raise and drop the callback.
        self.returned(code, offset, None, _frame(1))

    def resume(self) -> None:
        super().resume()
        self.tracing = True

    def begin(self, test: str) -> None:
        self.resume()
        self.scope = test

    def renew(self, test: str) -> None:
        """In a worker: what the parent held is dropped (`backend.follow`)."""
        self.facts = churn.Recorder(self.min_bytes)
        self.scope = test

    def stop(self) -> None:
        self.untrace()
        trace.release_tool(self.tool)
        self.tool = None


# -- the focus -------------------------------------------------------------------------------


class Focus(guard.Traced):
    """Every call made while `func` runs: the live blocks at its high-water mark and the
    peaks inside C calls, by line."""

    def __init__(
        self, func: str, min_bytes=BLOCK, given: int | None = None, checkpoint=None
    ):
        super().__init__()
        self.func = func
        self.checkpoint = checkpoint
        self.deferred = checkpoint is not None
        self.names = naming.Names()
        self.min_bytes = min_bytes
        self.given = given  # the input size the survey ranked, if it said
        self.depth = 0
        self.code = None
        self.sizes: set = set()
        #: The largest call by (input size the survey's, not the first at its size).
        self.pools: dict = {}
        self.outer = self.inner = None
        self.scope = "-"
        self.array_cache: dict = {}
        self._reset()

    @property
    def best(self) -> dict | None:
        """The call to report: one of the survey's input size if any ran, and a repeat at
        its size (no one-time cost) before a first call."""
        return self.pools[max(self.pools)] if self.pools else None

    def _reset(self):
        self.entry = self.high = self.next = self.peak = 0
        self.checkpoint_at = BLOCK
        self.snapshot = None
        self.calls: list = []  # [entry, inner peak, filename, line, nested peak]
        self.c_peaks: dict = {}
        self.rss_baseline = None
        self.rss_sampled = False
        self.rss_start = None
        self.rss_high = None
        self.rss_line = None
        self.rss_candidate = None
        self.rss_calls = 0
        self.rss_enabled = False
        self.arrays: list = []
        self.packed_candidates: list = []
        self.repeat_candidates: list = []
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
        if self.names.function(code) != self.func:
            return sys.monitoring.DISABLE
        if _ident() != _MAIN:
            return None
        self.depth += 1
        if self.depth == 1:
            given = _given(code, _frame(1))
            key = (given == self.given, given in self.sizes)
            self.sizes.add(given)
            if self.pools and key < max(self.pools):
                self.code = None
                return None
            if self.deferred:
                self.trace(FRAMES)
                self.deferred = False
            self._reset()
            self.code = code
            self.key = key
            self.valid = _is_tracing()
            self.entry, _ = _traced()
            self.guard.reset()
            self.rss_sampled = not runtime.reset_peak()
            status = runtime.status()
            self.rss_start = status.get("VmRSS")
            self.rss_enabled = self.rss_start is not None
            self.rss_baseline = status.get("VmHWM")
            self.rss_sampled |= self.rss_baseline is None
            self.rss_high = self.rss_start
            self.high = self.entry
            self.checkpoint_at = self.next = self.entry + BLOCK
            events = sys.monitoring.events
            sys.monitoring.set_events(
                self.inner,
                events.CALL | events.C_RETURN | events.C_RAISE | events.PY_RETURN,
            )
        return None

    def returned(self, code, _offset, _value):
        if self.names.function(code) != self.func:
            return sys.monitoring.DISABLE
        if _ident() != _MAIN or not self.depth:
            return None
        self.depth -= 1
        if not self.depth and self.code is not None:
            sys.monitoring.set_events(self.inner, 0)
            self.peak = max(self.peak, _traced()[1])
            self._close()
        return None

    def unwound(self, code, offset, _exc):
        # PY_UNWIND cannot be disabled: CPython would raise and drop the callback.
        self.returned(code, offset, None)

    # tool B: everything while it runs
    def _save(self, record):
        """Publish one complete record in the CLI's private directory."""
        path = self.checkpoint
        with open(path + ".tmp", "w", encoding="utf-8") as out:
            out.write(json.dumps(record) + "\n")
        os.replace(path + ".tmp", path)

    def _peaks(self):
        return sorted(([*k, v] for k, v in self.c_peaks.items()), key=lambda t: -t[2])[
            :LINES
        ]

    def _watch(self):
        current = _traced()[0]
        if (
            self.checkpoint
            and not self.pools
            and max(current, self.peak) >= self.checkpoint_at
        ):
            frame = _frame(2)
            while frame.f_code.co_filename == __file__ and frame.f_back:
                frame = frame.f_back
            sample = self.names.line(frame.f_code.co_filename, frame.f_lineno)
            excess = max(current, self.peak) - self.entry
            self._save(
                {"func": self.func, "excess": excess,
                 "sample": sample, "live": [], "c_peaks": self._peaks()}
            )  # fmt: skip
            self.checkpoint_at = self.entry + 2 * excess
        if current >= self.next:
            self.snapshot = None
            self.snapshot = tracemalloc.take_snapshot()
            self.high = _traced()[0]
            self.next = self.high + max(BLOCK, self.high - self.entry)

    def _array_facts(self, array):
        ident = id(array)
        cached = self.array_cache.get(ident)
        if cached is not None and cached[0]() is array:
            return cached[1]
        dtype = array.dtype
        lo = hi = fits = None
        why = "unsupported dtype"
        sample = ()
        if dtype.kind in "iub":
            if array.size:
                lo, hi = int(array.min()), int(array.max())
                if dtype.kind in "iu":
                    fits = _smallest_dtype(lo, hi, dtype)
                    why = "no narrower integer dtype fits" if fits is None else None
                else:
                    why = None
                count = min(ARRAY_SAMPLE, array.size)
                if count == 1:
                    indices = [0]
                else:
                    indices = [
                        i * (array.size - 1) // (count - 1) for i in range(count)
                    ]
                sample = tuple(map(int, array.flat[indices]))
            else:
                why = "empty array"
        allocation = tracemalloc.get_object_traceback(array)
        site = filename = line = None
        repeat_site = None
        if allocation:
            numpy_root = os.path.dirname(np.__file__) + os.sep
            visible = [
                frame
                for frame in allocation
                if not os.path.realpath(frame.filename).startswith(numpy_root)
            ]
            location = visible[-1] if visible else allocation[-1]
            filename, line = (
                location.filename,
                location.lineno,
            )  # pylint: disable=no-member
            site = self.names.line(filename, line)
            for frame in allocation:
                if frame.lineno in _repeat_sites(
                    frame.filename
                ):  # pylint: disable=no-member
                    repeat_site = self.names.line(
                        frame.filename, frame.lineno
                    )  # pylint: disable=no-member
        fact = {
            "site": site,
            "filename": filename,
            "line": line,
            "repeat_site": repeat_site,
            "dtype": dtype.name,
            "bytes": array.nbytes,
            "shape": array.shape,
            "range": [lo, hi] if lo is not None else None,
            "fits": fits,
            "why": why,
            "sample": sample,
        }

        try:
            ref = weakref.ref(array)
        except TypeError:
            return fact
        self.array_cache[ident] = (ref, fact)
        return fact

    def _inspect_arrays(self):
        frame = _frame(1)
        arrays = []
        seen = set()
        inside = False
        while frame is not None:
            for value in frame.f_locals.values():
                _held_arrays(value, arrays, seen)
            if frame.f_code is self.code:
                inside = True
                break
            frame = frame.f_back
        if not inside:
            return []
        facts = [
            self._array_facts(array)
            for array in arrays
            if array.nbytes >= self.min_bytes or array.size == 0
        ]
        active = {id(array) for array in arrays}
        for ident in self.array_cache.keys() - active:
            self.array_cache.pop(ident, None)
        self.packed_candidates = _packed_fields(facts)
        self.repeat_candidates = [
            (fact["repeat_site"], fact["bytes"])
            for fact in facts
            if fact["repeat_site"] is not None
        ]
        return facts

    def _sample_rss(self, line=None):
        if not self.rss_enabled:
            return
        status = runtime.status()
        high = status.get("VmHWM")
        if self.rss_sampled:
            if self.rss_baseline is not None and high and high > self.rss_baseline:
                self.rss_sampled = False
            else:
                high = status.get("VmRSS")
        if high is None:
            self.rss_enabled = False
        elif high > self.rss_high:
            self.rss_high = high
            self.rss_line = line

    def called(self, _code, _offset, function, _arg):
        if _ident() != _MAIN:
            return None
        self._watch()
        if _python(function):
            return None  # a Python function: its own events follow
        current, peak = _traced()
        self._raise(peak)
        self.guard.reset(peak)
        frame = _frame(1)
        self.calls.append(
            [current, current, frame.f_code.co_filename, frame.f_lineno, 0]
        )
        return None

    def c_returned(self, _code, _offset, function, _arg):
        if _ident() != _MAIN or not self.calls:
            return None
        if _python(function):
            return None
        entry, inner_peak, filename, lineno, nested = self.calls.pop()
        self.rss_candidate = (filename, lineno)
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
            name = arraylike.static(function, "__qualname__") or type(function).__name__
            key = (self.names.line(filename, lineno), name)
            self.c_peaks[key] = max(self.c_peaks.get(key, 0), transient)
        self.rss_calls += 1
        if self.rss_calls % RSS_INTERVAL == 0:
            self._sample_rss(self.rss_candidate)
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
        if (
            not self.valid
            or not _is_tracing()
            or (held is not None and excess <= held["excess"])
        ):
            self.snapshot = None
            return
        self._watch()
        self._sample_rss(self.rss_line or self.rss_candidate)
        untracked = RSS_ABSENT
        if self.rss_enabled:
            try:
                page = os.sysconf("SC_PAGE_SIZE")
            except (OSError, ValueError):
                self.rss_enabled = False
            else:
                rss_growth = max(0, self.rss_high - self.rss_start)
                traced_growth = max(0, excess)
                untracked = max(0, rss_growth - traced_growth - page)
        self.arrays = self._inspect_arrays()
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
                keys.setdefault(place, self.names.key(own.filename, own.lineno))
        self.pools[self.key] = {
            "func": self.func,
            "excess": excess,
            "repeat": self.key[1],
            "touched": sorted(self.guard.touched.get(self.scope, ())),
            "high": self.high - self.entry,
            "rss_peak": self.rss_high if self.rss_enabled else None,
            "rss_sampled": self.rss_sampled,
            "untracked": untracked,
            "untracked_at": (
                self.names.line(*self.rss_line)
                if isinstance(untracked, int) and untracked and self.rss_line
                else None
            ),
            "narrow": sorted(
                (
                    {
                        "site": fact["site"],
                        "dtype": fact["dtype"],
                        "fits": fact["fits"],
                        "range": fact["range"],
                        "bytes": fact["bytes"],
                    }
                    for fact in self.arrays
                    if fact["fits"] is not None
                ),
                key=lambda fact: -fact["bytes"],
            )[:LINES],
            "array_unavailable": [
                {
                    "site": fact["site"],
                    "dtype": fact["dtype"],
                    "bytes": fact["bytes"],
                    "why": fact["why"],
                }
                for fact in self.arrays
                if fact["range"] is None and fact["why"] is not None
            ][:LINES],
            "packed_candidates": [
                {"packed": packed, "field": field, "bytes": size}
                for packed, field, size in self.packed_candidates[:LINES]
            ],
            "repeat_candidates": [
                {"site": site, "bytes": size}
                for site, size in self.repeat_candidates[:LINES]
            ],
            "live": sorted(([*k, v] for k, v in live.items()), key=lambda t: -t[2])[
                :LINES
            ],
            "c_peaks": self._peaks(),
        }
        shown = {place for place, _, _ in self.pools[self.key]["live"]}
        self.pools[self.key]["keys"] = {p: k for p, k in keys.items() if p in shown}
        self.snapshot = None
        if self.checkpoint:
            self._save(self.best)

    def start(self) -> bool:
        """Tool A on, tool B registered with its events off (`started` turns them on
        while the focus function runs); False, holding neither, when either is taken."""
        events = sys.monitoring.events
        self.outer = trace.watch(
            "pysayme.peak",
            {events.PY_START: self.started, events.PY_RETURN: self.returned,
             events.PY_UNWIND: self.unwound},
        )  # fmt: skip
        if self.outer is None:
            return False
        self.inner = trace.watch(
            "pysayme.peak-focus",
            {events.CALL: self.called, events.C_RETURN: self.c_returned,
             events.C_RAISE: self.c_returned, events.PY_RETURN: self.any_returned},
            on=False,
        )  # fmt: skip
        if self.inner is None:
            trace.release_tool(self.outer)
            self.outer = None
            return False
        if not self.deferred:
            self.trace(FRAMES, afresh=True)
        return True

    def begin(self, test: str) -> None:
        if not self.deferred:
            self.resume()
        self.scope = test

    def records(self) -> list[dict]:
        """The call to report (`best`), if one ran."""
        best = self.best
        return [best] if best else []

    def stop(self) -> None:
        self.untrace()
        for tool in (self.outer, self.inner):
            trace.release_tool(tool)
        self.outer = self.inner = None


# -- the plugin ------------------------------------------------------------------------------


def _watch(min_bytes: int):
    """The survey, or with `FOCUS` set a focus (`GIVEN`: the input size)."""
    focus, given = os.environ.get(FOCUS), os.environ.get(GIVEN)
    if focus:
        return Focus(
            focus,
            given=int(given) if given else None,
            checkpoint=os.environ.get(CHECKPOINT),
        )
    return Survey(min_bytes)


def pytest_configure(config):
    """The survey (records by function) or a focus, written at the session's end. A focus
    measures this process alone."""
    followed = None if os.environ.get(FOCUS) else churn.BACKEND
    backend.configure(config, ENV, MIN_BYTES, _watch, "pysayme-peak", followed)


backend.follow(churn.BACKEND, lambda spec: Survey(spec["floor"]), Survey)


# -- judging ---------------------------------------------------------------------------------


#: The records of a focus's output (`churn.read_records`).
read = churn.read_records


def _python(function) -> bool:
    """Whether a callable runs Python code of its own: a function, a method, or a C
    wrapper of one (``functools.lru_cache``, ``functools.wraps``). Read from its type and
    fields: a project object's attribute hooks are not run."""
    if isa(function, (types.BuiltinFunctionType, types.MethodDescriptorType)):
        return False
    inner = function.__func__ if isa(function, types.MethodType) else function
    return isa(inner, types.FunctionType) or (
        arraylike.static(inner, "__wrapped__") is not None
    )


def _focus_lines(focus: dict) -> list[str]:
    """The additional details collected during one focus run."""
    out = []
    if focus.get("partial"):
        place = focus.get("sample")
        detail = f"sampled near {place}" if place else "best completed call"
        out.append(f"    partial focus ({detail}): {mb(focus['excess'])} above entry")
    if not focus.get("repeat", True) and not focus.get("partial"):
        out.append(
            "    focus: the test made no second call at this size; one-time costs may be in it"
        )
    if focus.get("touched"):
        out.append(f"    focus test touched tracemalloc: {', '.join(focus['touched'])}")
    for place, deep, size in focus["live"]:
        via = f" -> {deep}" if deep else ""
        out.append(f"    live at the peak: {place}{via}: {mb(size)}")
    for line, name, size in focus["c_peaks"]:
        out.append(f"    peak inside {name}, called at {line}: +{mb(size)}")
    if focus.get("rss_peak") is not None:
        label = "sampled peak" if focus.get("rss_sampled") else "peak"
        out.append(f"    {label} resident memory: {mb(focus['rss_peak'])}")
    gap = focus.get("untracked", RSS_ABSENT)
    if gap != RSS_ABSENT and gap:
        place = focus.get("untracked_at")
        via = f" near {place}" if place else ""
        out.append(
            f"    RSS beyond tracemalloc (untracked estimate): about {mb(gap)}{via}"
        )
    elif gap == 0 and not focus.get("rss_sampled"):
        out.append("    RSS beyond tracemalloc (untracked estimate): no positive gap")
    for array in focus.get("narrow", ()):
        site = f" at {array['site']}" if array.get("site") else ""
        lo, hi = array["range"]
        out.append(
            f"    narrowable live array{site}: {array['dtype']} -> "
            f"{array['fits']} ({lo}..{hi}), {mb(array['bytes'])}"
        )
    for candidate in focus.get("packed_candidates", ()):
        if not (candidate.get("packed") and candidate.get("field")):
            continue
        out.append(
            f"    candidate packed/split arrays: {candidate['packed']} and "
            f"{candidate['field']} ({mb(candidate['bytes'])})"
        )
    for candidate in focus.get("repeat_candidates", ()):
        out.append(
            f"    candidate repeat owner at {candidate['site']}: "
            f"{mb(candidate['bytes'])}; consider searchsorted on starts/counts"
        )
    return out


def report(row: dict, focus: dict | None) -> list[str]:
    """The lines of one ranked call, with its focus if it ran."""
    within = f", reached inside {row['within']}" if row.get("within") else ""
    out = [
        f"{row['func']}: held {mb(row['excess'])} above its start, {mb(row['over'])} "
        f"beyond its inputs ({mb(row['given'])}) and result ({mb(row['made'])}), "
        f"{row['ratio']:.1f}x the larger{within} ({trace.plural(row['calls'], 'call')} "
        "over the floor; this one in "
        f"{row['test']})"
    ]
    if row.get("once"):
        out.append(
            f"    left out: {trace.plural(row['once'], 'one-time cost')} "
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
        out.extend(_focus_lines(focus))
    return out
