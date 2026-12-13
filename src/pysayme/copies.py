"""The copies backend of the memory facts (docs/churn.md): copies and dtype conversions,
by the project line that asked for them.

``PYSAYME_COPIES=<facts>`` and ``-p pysayme.copies`` watch calls made at project lines (not
tests', main thread only) to numpy's copying and converting callables (`CALLABLES`:
``ndarray.astype``, ``ndarray.copy``, ``numpy.copy``, ``numpy.ascontiguousarray``,
``numpy.asfortranarray``, ``numpy.asarray``, ``numpy.asanyarray``, ``numpy.array``). Each call
is seen twice through ``sys.monitoring``: at ``CALL``, where its first argument (the array
of a method) and the line are read, and at ``C_RETURN``, when it is done. Between the two,
``tracemalloc`` (to which numpy reports its buffers) says how many bytes the call left
held: the new buffer, and the array object's own few hundred bytes; none when nothing was
copied.

The dtype converted from is the first argument's (or its type, for a list or a scalar).
The dtype converted to is read from the call's own source: its ``dtype`` argument (by
keyword, or in the position the callable takes it), when that is a name, an attribute or
a constant, evaluated in the calling frame. Without a ``dtype`` argument, a call on an
array keeps its dtype. Otherwise it is ``?``.

Facts, per process: one ``copy`` record per line key (as the memray backend's ``site``
records name a line: ``path:lineno#hash``), callable, and dtype pair, with the calls, a
`churn.Histogram` of the bytes each left held, the calls that copied nothing (under
`NONE` bytes), and the tests with the most bytes.
"""

from __future__ import annotations

# pylint: disable=too-many-instance-attributes

import ast
import collections
import linecache
import sys
import threading

import numpy as np

from . import __version__, churn, tensorcopies, trace, workers
from .arraylike import isa
from .allocs import top_tests
from .peak import Guard, _is_tracing, _Names, _start, _stop, _traced

ENV = "PYSAYME_COPIES"
BACKEND = "copies"
#: Bytes under which a call counts as having copied nothing (an array object's own size).
NONE = 1024
#: ``name -> (callable, position of its dtype argument or None, method)``.
CALLABLES = {
    "ndarray.astype": (np.ndarray.astype, 0, True),
    "ndarray.copy": (np.ndarray.copy, None, True),
    "numpy.copy": (np.copy, None, False),
    "numpy.ascontiguousarray": (np.ascontiguousarray, 1, False),
    "numpy.asfortranarray": (np.asfortranarray, 1, False),
    "numpy.asarray": (np.asarray, 1, False),
    "numpy.asanyarray": (np.asanyarray, 1, False),
    "numpy.array": (np.array, 1, False),
}
_WATCHED = {id(one): (name, at) for name, (one, at, _) in CALLABLES.items()}
_MAIN = threading.main_thread().ident
_ident = threading.get_ident
_frame = sys._getframe  # pylint: disable=protected-access
#: The node types a dtype argument may be made of to be evaluated again.
_PLAIN = (ast.Expression, ast.Name, ast.Attribute, ast.Constant, ast.Load)
EXACTNESS = churn.exactness(
    {
        # The net bytes held at the call's return: the buffer, and the array object.
        "copies": "exact",
        # Read from the call's source; `?` where its dtype argument is no plain name.
        "conversions": "resolved",
    }
)


def header(tool: str) -> dict:
    return {
        "kind": "run", "schema": churn.SCHEMA, "tool": tool,
        "versions": churn.versions(), "backend": BACKEND, "floor": 0,
        "caps": {"none": NONE, "callables": sorted(CALLABLES)},
        "exactness": EXACTNESS, "metrics": ["copies", "conversions"],
    }  # fmt: skip


def _span(code, offset: int) -> str | None:
    """The source of the call at `offset` in `code`, from its positions."""
    for at, (lo, hi, start, end) in enumerate(code.co_positions()):
        if at == offset // 2:
            break
    else:
        return None
    if lo is None or hi is None or start is None or end is None:
        return None
    lines = [linecache.getline(code.co_filename, n).encode() for n in range(lo, hi + 1)]
    if not lines or not lines[0]:
        return None
    if lo == hi:
        return lines[0][start:end].decode(errors="replace")
    text = lines[0][start:] + b"".join(lines[1:-1]) + lines[-1][:end]
    return text.decode(errors="replace")


#: What `dtype_argument` found: no dtype argument, or one that cannot be read again.
ABSENT, UNREAD = "absent", "unread"


def dtype_argument(text: str | None, at: int | None):
    """The dtype argument of the call `text` (by keyword, else in position `at`), compiled
    to evaluate again in its frame; `ABSENT` without one; `UNREAD` when the source cannot
    be read or the argument is no plain name, attribute or constant (evaluating it again
    could do something)."""
    try:
        call = ast.parse((text or "").strip(), mode="eval").body
    except SyntaxError:
        return UNREAD
    if not isinstance(call, ast.Call):
        return UNREAD
    found = next((k.value for k in call.keywords if k.arg == "dtype"), None)
    if found is None and at is not None and len(call.args) > at:
        found = call.args[at]
    if found is None:
        return UNREAD if any(k.arg is None for k in call.keywords) else ABSENT
    expression = ast.Expression(found)
    if not all(isinstance(node, _PLAIN) for node in ast.walk(expression)):
        return UNREAD
    return compile(expression, "<dtype>", "eval")


def arguments(text: str | None):
    """The arguments of the call `text`, each compiled to evaluate again in its frame
    (`UNREAD` where it is no plain name, attribute or constant): ``(positional,
    keywords)``; `UNREAD` when the source cannot be read."""
    try:
        call = ast.parse((text or "").strip(), mode="eval").body
    except SyntaxError:
        return UNREAD
    if not isinstance(call, ast.Call):
        return UNREAD

    def compiled(node):
        expression = ast.Expression(node)
        if not all(isinstance(one, _PLAIN) for one in ast.walk(expression)):
            return UNREAD
        return compile(expression, "<argument>", "eval")

    positional = [compiled(one) for one in call.args]
    keywords = {k.arg: compiled(k.value) for k in call.keywords if k.arg is not None}
    if any(k.arg is None for k in call.keywords):
        keywords["**"] = UNREAD
    return positional, keywords


def _evaluated(found, frame) -> tuple:
    """`arguments` evaluated in `frame`: tensorcopies' `UNREAD` where one cannot be."""
    if found is UNREAD:
        return [tensorcopies.UNREAD], {}

    def value(code):
        if code is UNREAD:
            return tensorcopies.UNREAD
        try:
            # pylint: disable-next=eval-used
            return eval(code, frame.f_globals, frame.f_locals)
        except Exception:  # pylint: disable=broad-exception-caught
            return tensorcopies.UNREAD

    positional, keywords = found
    args = [value(one) for one in positional]
    named = {k: value(one) for k, one in keywords.items()}
    if tensorcopies.UNREAD in named.values():
        args.append(tensorcopies.UNREAD)
    return args, named


def _source(value) -> str:
    """The dtype of an array, else the name of `value`'s type (read from the type alone)."""
    if isa(value, np.ndarray):
        return value.dtype.str
    return type(value).__name__


class Recorder:
    """The facts of a process's copies, as they are made."""

    def __init__(self):
        self.scope = "-"
        self.lines: dict = {}  # (line, func, callable, from, to, direction) -> entry

    def add(self, key: tuple, size: int) -> None:
        """One call: `key` is (line, function, callable, from, to[, direction]), the
        direction ``same`` when not given; `size` the bytes it copied."""
        key = key if len(key) == 6 else (*key, "same")
        got = self.lines.get(key)
        if got is None:
            got = self.lines[key] = {
                "calls": 0, "copied": 0, "none": 0, "bytes": churn.Histogram(),
                "tests": collections.Counter(),
            }  # fmt: skip
        size = max(size, 0)
        got["calls"] += 1
        got["copied"] += size
        got["none"] += size < NONE
        got["bytes"].add(size, self.scope)
        got["tests"][self.scope] += size

    def records(self, tool: str) -> list[dict]:
        out = [header(tool)]
        for key, got in sorted(self.lines.items()):
            line, func, name, source, target, went = key
            row = {
                "kind": "copy", "line": line, "func": func, "callable": name,
                "from": source, "to": target, "direction": went, "calls": got["calls"],
                "copied": got["copied"], "none": got["none"],
                "bytes": got["bytes"].to_json(), "tests": top_tests(got["tests"]),
            }  # fmt: skip
            if name.startswith(("Tensor.", "torch.")):
                row["bytes_from"] = "shape"  # tracemalloc cannot see torch's allocator
            out.append(row)
        return out


class Watch(trace.Tool):
    """``CALL`` and ``C_RETURN`` at project lines, into a `Recorder`."""

    def __init__(self):
        self.names = _Names()
        self.facts = Recorder()
        self.tool = None
        self.open: list = []  # [(id(code), offset, key, held at the call, bytes)]
        self.dtypes: dict = {}  # (id(code), offset) -> the compiled dtype argument
        self.torch: dict = {}  # tensorcopies.callables(), once torch is imported
        self.keys: dict = {}  # (filename, lineno) -> line key
        self.started = False  # whether `start` started tracemalloc
        self.guard = Guard(self)

    @property
    def scope(self) -> str:
        return self.facts.scope

    def lost(self) -> None:
        """A test stopped tracing or cleared its traces: no open call can be measured."""
        self.open = []

    def fold(self) -> None:
        """A test resets the peak: nothing here reads it."""

    def resume(self) -> None:
        """Between tests: tracing a test stopped starts again, and no call is open."""
        self.guard.resume()
        self.open = []
        if not self.torch:
            self.torch = tensorcopies.callables()
        if not _is_tracing():
            _start(1)

    def called(self, code, offset, function, arg0):
        if _ident() != _MAIN:
            return None
        rel = self.names.project(code.co_filename)
        if not rel or trace.accessor(code):
            return sys.monitoring.DISABLE
        watched = _WATCHED.get(id(function))
        if watched is None:
            torch = self.torch.get(id(function))
            if torch is not None and torch[1] is function:
                self._tensor(code, offset, rel, torch[0], arg0)
            return None
        if not _is_tracing():
            return None
        name, at = watched
        frame = _frame(1)
        source = _source(arg0)
        target = self._target(code, offset, at, frame, arg0, source)
        key = (self._line(code, frame, rel), f"{rel}:{code.co_qualname}", name, source,
               target, "same")  # fmt: skip
        self.open.append((id(code), offset, key, _traced()[0], None))
        return None

    def _line(self, code, frame, rel) -> str:
        lineno = frame.f_lineno
        line = self.keys.get((code.co_filename, lineno))
        if line is None:
            line = churn.line_key(code.co_filename, lineno, f"{rel}:{lineno}")
            self.keys[(code.co_filename, lineno)] = line
        return line

    def _tensor(self, code, offset, rel, name, arg0) -> None:
        """A torch call: what it copies, worked out now (`tensorcopies.event`), noted
        when it returns."""
        frame = _frame(2)
        site = (id(code), offset)
        found = self.dtypes.get(site)
        if found is None:
            found = self.dtypes[site] = arguments(_span(code, offset))
        try:
            args, keywords = _evaluated(found, frame)
            if not name.startswith("Tensor.") and args:
                args = args[1:]  # a function's first argument is its data: arg0
            got = tensorcopies.event(name, arg0, args, keywords)
        except Exception:  # pylint: disable=broad-exception-caught
            return
        key = (self._line(code, frame, rel), f"{rel}:{code.co_qualname}", name,
               got["from"], got["to"], got["direction"])  # fmt: skip
        self.open.append((id(code), offset, key, None, got["bytes"]))

    def _target(self, code, offset, at, frame, arg0, source) -> str:
        site = (id(code), offset)
        found = self.dtypes.get(site)
        if found is None:
            found = self.dtypes[site] = dtype_argument(_span(code, offset), at)
        if found is ABSENT:
            return source if isa(arg0, np.ndarray) else "?"
        if found is UNREAD:
            return "?"
        try:
            # pylint: disable-next=eval-used
            return np.dtype(eval(found, frame.f_globals, frame.f_locals)).str
        except Exception:  # pylint: disable=broad-exception-caught
            return "?"

    def returned(self, code, offset, _function, _arg0):
        if not self.open or _ident() != _MAIN:
            return None
        code_id, at, key, held, size = self.open[-1]
        if code_id != id(code) or at != offset:
            return None
        self.open.pop()
        if held is None:
            self.facts.add(key, size)
        elif _is_tracing():
            self.facts.add(key, _traced()[0] - held)
        return None

    def raised(self, code, offset, _function, _arg0):
        if self.open and self.open[-1][:2] == (id(code), offset):
            self.open.pop()

    def start(self) -> bool:
        self.started = not _is_tracing()
        if self.started:
            _start(1)
        self.guard.install()
        self.torch = tensorcopies.callables()
        events = sys.monitoring.events
        self.tool = trace.watch(
            "pysayme.copies",
            {events.CALL: self.called, events.C_RETURN: self.returned,
             events.C_RAISE: self.raised},
        )  # fmt: skip
        return self.tool is not None

    def stop(self) -> None:
        """Give the tool id back, and stop ``tracemalloc`` if `start` started it."""
        super().stop()
        self.guard.uninstall()
        if self.started and _is_tracing():
            _stop()
        self.started = False


class Plugin:
    """Copies watched from the session's start; the facts written at its end."""

    def __init__(self, path: str, _floor: int = 0):
        self.path = path
        self.watch = Watch()
        self.count = 0

    def pytest_sessionstart(self, session):  # pylint: disable=unused-argument
        self.watch.start()

    def pytest_runtest_setup(self, item):
        self.count += 1
        self.watch.facts.scope = item.nodeid
        self.watch.resume()

    def pytest_sessionfinish(self, session):  # pylint: disable=unused-argument
        self.watch.stop()
        if self.count:  # not an xdist controller: its workers ran the tests
            lines = self.watch.facts.records(__version__) + self.watch.guard.lines()
            churn.append(self.path, lines)


def pytest_configure(config):
    made = churn.configure(config, ENV, 0, Plugin, "pysayme-copies")
    if made is not None:
        workers.register(config, BACKEND, made.path, 0, made.watch)


def _renew(watch: Watch, test: str) -> None:
    watch.facts = Recorder()
    watch.facts.scope = test
    watch.open = []


@workers.collector(BACKEND)
def child(spec: dict, held):
    """A worker's watch (`pysayme.workers`)."""
    held = held if isinstance(held, Watch) else None
    return workers.watched(
        spec,
        held,
        Watch,
        _renew,
        lambda w: w.facts.records(__version__) + w.guard.lines(),
    )
