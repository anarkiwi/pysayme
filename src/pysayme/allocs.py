"""The memray backend of the memory facts (docs/efficiency/memory.md): every allocation, by line.

``PYSAYME_CHURN=<facts>`` and ``-p pysayme.allocs`` run each test under its own
``memray.Tracker`` (`Tracking`, a watch of `pysayme.backend`). When the test ends, the
capture is read in the same process, folded into facts, and deleted
(``PYSAYME_CHURN_KEEP=<dir>`` keeps it). One tracker a test gives every fact a test's own
scope, and leaves out what collection and imports allocate before the first test.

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

from . import backend, churn, naming, recovery, trace, workers
from .extract import parse_source

ENV = "PYSAYME_CHURN"
KEEP = ENV + "_KEEP"
NATIVE = ENV + "_NATIVE"
BACKEND = "memray"
#: Tests kept per site, by volume; the rest are summed under ``"..."`` (`churn.top_tests`).
TESTS = churn.TESTS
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


def header() -> dict:
    return churn.run_header(
        BACKEND, 0, {"tests_per_site": TESTS}, EXACTNESS,
        ["volume", "mapped", "allocations", "lifetime", "outlived"], sees=FLOOR,
    )  # fmt: skip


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
                tree = parse_source(Path(filename).read_text(encoding="utf-8"))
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

    def __init__(self, names: naming.Names):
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
        startup = ""
        for function, filename, lineno in frames:
            module = naming.COMPILERS.get(function)
            if module and filename.endswith("/" + module.replace(".", "/") + ".py"):
                startup = "<jit>"
            rel = self.names.project(filename)
            if rel:
                if function == "<module>" and not startup:
                    startup = "<module>"
                project.append((function, filename, lineno, rel))
            elif not tested and trace.project_file(filename):
                tested = trace.testing(trace.relative(filename, self.names.base))
        if not project:
            return ("(test)" if tested else "(other)", "", "", ())
        function, filename, lineno, rel = project[0]
        site = self.names.key(filename, lineno)
        innermost = frames[0] if frames else None
        within = ""
        if innermost is not None and not self.names.project(innermost[1]):
            within = f"{naming.dependency(innermost[1])}:{innermost[2]}"
        if startup:
            owner = f"{rel}:{startup}"
            return site, f"{startup} {within}".rstrip(), owner, (owner,)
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

    def __init__(self, names: naming.Names | None = None):
        self.stacks = _Stacks(names or naming.Names())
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
        threads = set()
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
            threads.add(record.tid)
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
             "peak": reader.metadata.peak_memory, "outlived": outlived,
             "allocating_threads": len(threads)}
        )  # fmt: skip

    def untracked(self, test: str, why: str) -> None:
        self.tests.append({"kind": "test", "test": test, "tracked": False, "why": why})

    def records(self) -> list[dict]:
        out = [header()]
        for (site, within), entry in sorted(self.sites.items()):
            out.append(
                {"kind": "site", "line": site, "within": within, "func": entry["func"],
                 **{k: entry[k] for k in ("volume", "mapped", "allocations", "freed",
                                          "outlived", "outlived_allocations")},
                 "size": entry["size"].to_json(), "lifetime": entry["lifetime"].to_json(),
                 "tests": churn.top_tests(entry["tests"])}
            )  # fmt: skip
        for func, (own, n, incl, m) in sorted(self.funcs.items()):
            out.append(
                {"kind": "volume", "func": func, "self": own, "self_allocations": n,
                 "inclusive": incl, "inclusive_allocations": m}
            )  # fmt: skip
        return out + self.tests


# -- the watch -------------------------------------------------------------------------------


class Tracking:
    """One tracker per test, its capture folded as the test ends: a watch
    (`pysayme.backend`) whose facts go to `path`, where a forked worker's are written
    too."""

    def __init__(self, path: str, keep: str | None, native: bool):
        self.path, self.keep, self.native = path, keep, native
        self.follow = workers.following()
        self.folder = Folder()
        self.tmp: str | None = None
        self.count = 0
        self.tracker = None
        self.capture = ""

    def start(self) -> bool:
        self.tmp = tempfile.mkdtemp(
            prefix="pysayme-churn-", dir=os.environ.get(recovery.DIRECTORY)
        )
        return True

    def begin(self, test: str) -> None:
        from memray import Tracker

        self.count += 1
        self.capture = os.path.join(
            self.keep or self.tmp, f"{os.getpid()}-{self.count}.bin"
        )
        try:
            # A forked worker cannot start a tracker of its own: memray follows it into
            # ``<capture>.<pid>`` (`pysayme.workers`).
            tracker = Tracker(
                self.capture, native_traces=self.native, follow_fork=self.follow
            )
            tracker.__enter__()  # pylint: disable=unnecessary-dunder-call
        except (RuntimeError, OSError) as err:  # another tracker active, say
            self.folder.untracked(test, str(err) or type(err).__name__)
            return
        self.tracker = tracker

    def end(self, test: str) -> None:
        tracker, self.tracker = self.tracker, None
        if tracker is None:
            return
        tracker.__exit__(None, None, None)
        try:
            self.folder.fold(self.capture, test)
        finally:
            if not self.keep:
                os.remove(self.capture)
        for forked in sorted(glob.glob(glob.escape(self.capture) + ".*")):
            self.fold_forked(forked, test)

    def fold_forked(self, path: str, test: str) -> None:
        """A forked worker's capture, written as that worker's facts: what it had
        captured by the end of the test that forked it."""
        folder = Folder(self.folder.stacks.names)
        try:
            folder.fold(path, test)
            churn.append(self.path, folder.records())
        except Exception as err:  # pylint: disable=broad-exception-caught
            folder.untracked(test, f"forked worker {path}: {err!r}")
            churn.append(self.path, folder.records())
        finally:
            if not self.keep:
                os.remove(path)

    def stop(self) -> None:
        tmp, self.tmp = self.tmp, None
        if tmp is not None:
            try:
                os.rmdir(tmp)
            except OSError:
                pass

    def spec(self) -> dict:
        return {"native": self.native}

    def checkpoint(self):
        """Snapshot aggregate keys resolved in the most recent capture."""
        recent = Folder(self.folder.stacks.names)
        recent.tests = self.folder.tests[-1:]
        for site, within, _, funcs in self.folder.stacks.ids.values():
            key = site, within
            recent.sites[key] = self.folder.sites[key]
            for func in funcs:
                if func in self.folder.funcs:
                    recent.funcs[func] = self.folder.funcs[func]
        return recent.records()

    def records(self) -> list[dict]:
        return self.folder.records()


def _watch(_floor: int) -> Tracking:
    """The watch `backend.configure` registers: memray is needed from here on."""
    try:
        import memray  # pylint: disable=unused-import
    except ImportError as err:
        raise pytest.UsageError(
            "pysayme churn collect --backend memray needs memray: "
            "pip install 'pysayme[churn]'"
        ) from err
    keep = os.environ.get(KEEP) or None
    if keep:
        os.makedirs(keep, exist_ok=True)
    return Tracking(os.environ[ENV], keep, bool(os.environ.get(NATIVE)))


def pytest_configure(config):
    backend.configure(config, ENV, 0, _watch, "pysayme-churn", BACKEND)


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
        return folder.records()


@workers.collector(BACKEND)
def child(spec: dict, held, how: str):  # pylint: disable=unused-argument
    """A spawned worker's tracker. memray cannot start one in a forked worker: the test's
    tracker follows it (`Tracking.fold_forked`)."""
    return None if how == "fork" else _Tracker(spec)
