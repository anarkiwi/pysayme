"""The memray backend of the memory facts (docs/churn.md): every allocation, by line.

``PYSAYME_CHURN=<facts>`` and ``-p pysayme.allocs`` run each test under its own
``memray.Tracker``. When the test ends, the capture is read in the same process, folded into
facts, and deleted (``PYSAYME_CHURN_KEEP=<dir>`` keeps it). One tracker a test gives every
fact a test's own scope, and leaves out what collection and imports allocate before the first
test.

An allocation is charged to the innermost project line in its stack (``site``), and to the
dependency line it was made in when that is not the project's (``within``): the line inside
numpy, SciPy or matplotlib. A stack with no project frame is charged to ``(test)`` when a test
file is in it, else ``(other)``.

Facts, per process:

- ``site``: one (line, dependency line): bytes allocated on the heap (``volume``) and mapped
  (``mapped``: ``mmap``, as ``np.memmap`` does), allocations, a `churn.Histogram` of their
  sizes and of the lifetimes of those freed during their test, the bytes freed during the test
  and the bytes and allocations that outlived it (held at its end: a cache, a global, a fixture),
  and the tests with the most volume (`TESTS`).
- ``volume``: one project function: what it allocated itself (``self``: its line is the
  innermost project frame) and with its callees (``inclusive``), bytes and allocations.
- ``test``: one test: its volume, mapped bytes, allocations, memray's peak (the most held at
  once during the test, every allocator) and the bytes that outlived it; or why it was not
  tracked.

A lifetime is measured on the allocation clock: the bytes allocated, by anyone, between an
allocation and its free. It repeats from run to run where time would not, and reads as "how
much work happened while it was held".

What memray sees: every ``malloc``-family and ``mmap`` call, which is every array buffer. With
``trace_python_allocators`` off (the default here), Python's small objects are seen only as
the arenas pymalloc maps, not one by one. A block ``realloc`` moves away may show no record of
its move, and then counts as outliving its test.
"""

from __future__ import annotations

# memray is imported where it is used: it is an optional dependency.
# pylint: disable=too-many-instance-attributes,import-outside-toplevel
# pylint: disable=too-few-public-methods

import ast
import glob
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import pytest

from . import __version__, churn, trace, workers
from .peak import _Names, _site

ENV = "PYSAYME_CHURN"
KEEP = ENV + "_KEEP"
NATIVE = ENV + "_NATIVE"
BACKEND = "memray"
#: Tests kept per site, by volume; the rest are summed under ``"..."``.
TESTS = 8
#: Frames read from each stack.
DEPTH = 64
EXACTNESS = churn.exactness(
    {
        "peak": "per test",  # memray's high-water mark of the test, every allocator
        "volume": "exact",
        "mapped": "exact",
        "allocations": "exact",
        "lifetime": "exact",  # on the allocation clock
        "outlived": "exact",
    }
)
#: What memray cannot see, stated in the header.
FLOOR = "malloc and mmap calls; pymalloc's small objects only as its arenas"


def header(tool: str) -> dict:
    return {
        "kind": "run", "schema": churn.SCHEMA, "tool": tool, "versions": churn.versions(),
        "backend": BACKEND, "floor": 0, "sees": FLOOR, "caps": {"tests_per_site": TESTS},
        "exactness": EXACTNESS, "metrics": ["volume", "mapped", "allocations",
                                            "lifetime", "outlived"],
    }  # fmt: skip


# -- names -----------------------------------------------------------------------------------


class _Defs:
    """A file's ``co_qualname`` at a line: the innermost ``def`` or ``class`` around it."""

    def __init__(self):
        self.files: dict = {}

    def _spans(self, filename):
        spans = self.files.get(filename)
        if spans is None:
            spans = []
            try:
                tree = ast.parse(Path(filename).read_text(encoding="utf-8"))
            except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
                tree = None
            if tree is not None:
                self._walk(tree.body, "", spans)
            self.files[filename] = spans
        return spans

    def _walk(self, body, prefix, spans):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + node.name
                spans.append((node.lineno, node.end_lineno, name))
                self._walk(node.body, name + ".<locals>.", spans)
            elif isinstance(node, ast.ClassDef):
                self._walk(node.body, prefix + node.name + ".", spans)
            else:
                for field in ("body", "orelse", "finalbody", "handlers"):
                    inner = getattr(node, field, None)
                    if isinstance(inner, list):
                        self._walk(inner, prefix, spans)

    def qualname(self, filename: str, lineno: int, function: str) -> str:
        start, outer = -1, ""
        for lo, hi, name in self._spans(filename):
            if start <= lo <= lineno <= hi:
                start, outer = lo, name
        if function.startswith("<") and function != "<module>":
            return f"{outer}.<locals>.{function}" if outer else function
        return outer or "<module>"


class _Stacks:
    """What a stack is charged to, resolved once per memray stack id. Stack ids are a
    capture's own: `forget` between captures."""

    def __init__(self, names: _Names):
        self.names = names
        self.defs = _Defs()
        self.ids: dict = {}

    def forget(self) -> None:
        self.ids = {}

    def resolve(self, record):
        sid = record.stack_id
        got = self.ids.get(sid)
        if got is None:
            got = self.ids[sid] = self._resolve(record.stack_trace(max_stacks=DEPTH))
        return got

    def _resolve(self, frames):
        """``(site, within, own function, every project function)`` of a stack, innermost
        frame first."""
        project = []
        tested = False
        for function, filename, lineno in frames:
            rel = self.names.project(filename)
            if rel:
                project.append((function, filename, lineno, rel))
            elif not tested and trace.project_file(filename):
                tested = trace.testing(trace.relative(filename, self.names.base))
        if not project:
            return ("(test)" if tested else "(other)", "", "", ())
        function, filename, lineno, rel = project[0]
        site = churn.line_key(filename, lineno, f"{rel}:{lineno}")
        innermost = frames[0] if frames else None
        within = ""
        if innermost is not None and not self.names.project(innermost[1]):
            within = f"{_site(innermost[1])}:{innermost[2]}"
        funcs = []
        for function, filename, lineno, rel in project:
            func = f"{rel}:{self.defs.qualname(filename, lineno, function)}"
            if func not in funcs:
                funcs.append(func)
        return (site, within, funcs[0], tuple(funcs))


# -- folding a capture -----------------------------------------------------------------------


def _site_entry() -> dict:
    return {
        "func": "", "volume": 0, "mapped": 0, "allocations": 0, "freed": 0,
        "outlived": 0, "outlived_allocations": 0, "size": churn.Histogram(),
        "lifetime": churn.Histogram(), "tests": defaultdict(int),
    }  # fmt: skip


class Folder:
    """The facts of a process's tests, folded one capture at a time."""

    def __init__(self, names: _Names | None = None):
        self.stacks = _Stacks(names or _Names())
        self.sites: dict = {}
        self.funcs: dict = defaultdict(lambda: [0, 0, 0, 0])  # self, n, incl, n
        self.tests: list = []

    def fold(self, path, test: str) -> None:
        """Fold the capture at `path`, made while `test` ran."""
        from memray import (
            AllocatorType,
            FileReader,
        )

        frees = {AllocatorType.FREE, AllocatorType.MUNMAP, AllocatorType.PYMALLOC_FREE}
        mapped = {AllocatorType.MMAP}
        reader = FileReader(path)
        self.stacks.forget()
        live: dict = {}
        clock = volume = mapped_bytes = allocations = 0
        for record in reader.get_allocation_records():
            kind = record.allocator
            if kind in frees:
                held = live.pop(record.address, None)
                if held is not None:
                    size, born, entry = held
                    entry["freed"] += size
                    entry["lifetime"].add(clock - born)
                continue
            size = record.size
            site, within, own, funcs = self.stacks.resolve(record)
            entry = self.sites.get((site, within))
            if entry is None:
                entry = self.sites[(site, within)] = _site_entry()
                entry["func"] = own
            allocations += 1
            entry["allocations"] += 1
            entry["size"].add(size)
            entry["tests"][test] += size
            if kind in mapped:
                entry["mapped"] += size
                mapped_bytes += size
            else:
                entry["volume"] += size
                volume += size
                if funcs:
                    self.funcs[funcs[0]][0] += size
                    self.funcs[funcs[0]][1] += 1
                for func in funcs:
                    self.funcs[func][2] += size
                    self.funcs[func][3] += 1
            clock += size
            live[record.address] = (size, clock, entry)
        outlived = 0
        for size, _, entry in live.values():
            entry["outlived"] += size
            entry["outlived_allocations"] += 1
            outlived += size
        self.tests.append(
            {"kind": "test", "test": test, "tracked": True, "volume": volume,
             "mapped": mapped_bytes, "allocations": allocations,
             "peak": reader.metadata.peak_memory, "outlived": outlived}
        )  # fmt: skip

    def untracked(self, test: str, why: str) -> None:
        self.tests.append({"kind": "test", "test": test, "tracked": False, "why": why})

    def lines(self, tool: str) -> list[dict]:
        out = [header(tool)]
        for (site, within), entry in sorted(self.sites.items()):
            out.append(
                {"kind": "site", "line": site, "within": within, "func": entry["func"],
                 **{k: entry[k] for k in ("volume", "mapped", "allocations", "freed",
                                          "outlived", "outlived_allocations")},
                 "size": entry["size"].to_json(), "lifetime": entry["lifetime"].to_json(),
                 "tests": top_tests(entry["tests"])}
            )  # fmt: skip
        for func, (own, n, incl, m) in sorted(self.funcs.items()):
            out.append(
                {"kind": "volume", "func": func, "self": own, "self_allocations": n,
                 "inclusive": incl, "inclusive_allocations": m}
            )  # fmt: skip
        return out + self.tests


def top_tests(tests: dict) -> dict:
    """The `TESTS` tests with the most volume, and the rest summed under ``"..."``."""
    order = sorted(tests.items(), key=lambda t: (-t[1], t[0]))
    out = dict(order[:TESTS])
    rest = sum(v for _, v in order[TESTS:])
    if rest:
        out["..."] = out.get("...", 0) + rest
    return out


# -- the plugin ------------------------------------------------------------------------------


class Plugin:
    """One tracker per test; the facts appended to `path` when the session ends."""

    def __init__(self, path: str, keep: str | None, native: bool):
        self.path, self.keep, self.native = path, keep, native
        self.follow = os.environ.get("PYSAYME_CHILDREN", "1") != "0"
        self.folder = Folder()
        self.tmp = tempfile.mkdtemp(prefix="pysayme-churn-")
        self.count = 0

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(
        self, item, nextitem
    ):  # pylint: disable=unused-argument
        from memray import Tracker

        self.count += 1
        path = os.path.join(self.keep or self.tmp, f"{os.getpid()}-{self.count}.bin")
        try:
            # A forked worker cannot start a tracker of its own: memray follows it into
            # ``<path>.<pid>`` (`pysayme.workers`).
            tracker = Tracker(path, native_traces=self.native, follow_fork=self.follow)
            tracker.__enter__()  # pylint: disable=unnecessary-dunder-call
        except (RuntimeError, OSError) as err:  # another tracker active, say
            self.folder.untracked(item.nodeid, str(err) or type(err).__name__)
            yield
            return
        try:
            yield
        finally:
            tracker.__exit__(None, None, None)
        try:
            self.folder.fold(path, item.nodeid)
        finally:
            if not self.keep:
                os.remove(path)
        for forked in sorted(glob.glob(glob.escape(path) + ".*")):
            self.fold_forked(forked, item.nodeid)

    def fold_forked(self, path: str, test: str) -> None:
        """A forked worker's capture, written as that worker's facts: what it had
        captured by the end of the test that forked it."""
        folder = Folder(self.folder.stacks.names)
        try:
            folder.fold(path, test)
            churn.append(self.path, folder.lines(__version__))
        except Exception as err:  # pylint: disable=broad-exception-caught
            folder.untracked(test, f"forked worker {path}: {err!r}")
            churn.append(self.path, folder.lines(__version__))
        finally:
            if not self.keep:
                os.remove(path)

    def pytest_sessionfinish(self, session):  # pylint: disable=unused-argument
        if not self.count:
            return  # an xdist controller: its workers ran the tests
        churn.append(self.path, self.folder.lines(__version__))
        try:
            os.rmdir(self.tmp)
        except OSError:
            pass


def pytest_configure(config):
    path = os.environ.get(ENV)
    if not path:
        return
    try:
        import memray  # pylint: disable=unused-import
    except ImportError as err:
        raise pytest.UsageError(
            "pysayme churn --backend memray needs memray: pip install 'pysayme[churn]'"
        ) from err
    keep = os.environ.get(KEEP) or None
    if keep:
        os.makedirs(keep, exist_ok=True)
    plugin = Plugin(path, keep, bool(os.environ.get(NATIVE)))
    config.pluginmanager.register(plugin, "pysayme-churn")
    workers.register(config, BACKEND, path, native=plugin.native)


class _Tracker:
    """memray over a spawned worker's life, folded as it exits (`pysayme.workers`)."""

    def __init__(self, spec: dict):
        from memray import Tracker

        self.spec = spec
        fd, self.path = tempfile.mkstemp(prefix="pysayme-child-", suffix=".bin")
        os.close(fd)
        os.remove(self.path)
        self.tracker = Tracker(self.path, native_traces=bool(spec.get("native")))
        self.tracker.__enter__()  # pylint: disable=unnecessary-dunder-call

    def stop(self) -> None:
        if self.tracker is not None:
            self.tracker.__exit__(None, None, None)
            self.tracker = None

    def __call__(self) -> list[dict]:
        if self.tracker is None:
            return []
        self.stop()
        folder = Folder()
        try:
            folder.fold(self.path, self.spec["test"])
        finally:
            os.remove(self.path)
        return folder.lines(__version__)


@workers.collector(BACKEND)
def child(spec: dict, held):  # pylint: disable=unused-argument
    """A spawned worker's tracker. memray cannot start one in a forked worker: the test's
    tracker follows it (`Plugin.fold_forked`)."""
    return _Tracker(spec)
