"""Worker processes a test starts, followed by the churn backend that runs it (docs/churn.md).

While a test runs under the tracemalloc, memray, arrays, copies or process backend, the
processes it starts are measured too: a ``DataLoader``'s workers, a ``multiprocessing``
pool, a ``ProcessPoolExecutor``, a ``subprocess`` running Python.

- **Spawned** (a new interpreter: the ``spawn`` and ``forkserver`` start methods, a
  ``subprocess``): during each test ``PYSAYME_CHILD`` holds the backend, the facts file and
  the test, and ``PYTHONPATH`` starts with ``pysayme/_child``, whose ``sitecustomize.py``
  calls `start_child` before the child imports anything else. The child runs the backend
  for its whole life.
- **Forked**: ``os.register_at_fork`` starts the child's collection in the child, from
  the parent's watch as it was at the fork (its tool id, its tracemalloc traces), with
  the records the parent held dropped. memray cannot start a second tracker in a forked
  child: its backend asks memray to follow the fork (``follow_fork``) and folds the
  child's capture at the end of the test instead (`pysayme.allocs`).

When the child exits (``atexit``; a ``multiprocessing`` worker's finalizers, since those
workers leave through ``os._exit``), it appends to the facts file its own ``run`` header,
its backend's records, scoped to the test that started it, and one ``process`` record:
its pid, its ``parent`` pid, how it started (``spawn`` or ``fork``), and its page faults
and resident memory over its life (`pysayme.process`). A child that ends through
``os._exit`` outside ``multiprocessing``, or is killed, writes nothing.

``PYSAYME_CHILDREN=0`` (``churn collect --no-children``) follows nothing.
"""

from __future__ import annotations

import atexit
import importlib
import json
import multiprocessing.util
import os
import sys

from . import __version__, churn

ENV = "PYSAYME_CHILD"
#: ``0`` follows no worker process.
FOLLOW = "PYSAYME_CHILDREN"
#: The backends that follow their workers, and the modules that run them.
BACKENDS = {
    "tracemalloc": "peak", "memray": "allocs", "arrays": "arrays", "copies": "copies",
    "process": "process",
}  # fmt: skip
#: backend -> ``collect(spec, held)``: what the backend's module collects in a child, given
#: the watch a fork inherited (else None): a callable that stops and gives the records.
COLLECTORS: dict = {}
_CHILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_child")

#: In a test's process: (the spec a child is given, the backend's watch) while a test runs.
_HELD: list = [None]
#: In a child: what it collects (a `_Child`), until it writes.
_RUNNING: list = [None]


def collector(backend: str):
    """Register the decorated function as `backend`'s `COLLECTORS` entry."""

    def held(function):
        COLLECTORS[backend] = function
        return function

    return held


def _module(backend: str):
    """The module that runs `backend` (imported by name: it imports this one)."""
    return importlib.import_module(f"{__package__}.{BACKENDS[backend]}")


def following() -> bool:
    return os.environ.get(FOLLOW, "1") != "0"


# -- the test's process ----------------------------------------------------------------------


class Follow:
    """Around each test: what its children are told, and what a fork starts from."""

    def __init__(self, spec: dict, held=None):
        self.spec = spec
        self.held = held
        self.saved: dict = {}

    def pytest_runtest_logstart(
        self, nodeid, location
    ):  # pylint: disable=unused-argument
        """Before the test's setup: its children are told who they work for."""
        spec = {**self.spec, "test": nodeid}
        self.saved = {name: os.environ.get(name) for name in (ENV, "PYTHONPATH")}
        os.environ[ENV] = json.dumps(spec)
        ahead = self.saved["PYTHONPATH"]
        if _CHILD not in (ahead or "").split(os.pathsep):
            os.environ["PYTHONPATH"] = _CHILD + (os.pathsep + ahead if ahead else "")
        _HELD[0] = (spec, self.held)

    def pytest_runtest_logfinish(
        self, nodeid, location
    ):  # pylint: disable=unused-argument
        """After its teardown: the environment as it was."""
        _HELD[0] = None
        for name, value in self.saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self.saved = {}


def register(config, backend: str, path: str, floor: int = 0, held=None, **extra):
    """Follow the workers of the tests `config` runs under `backend`, writing to `path`;
    `held`: the watch a forked worker starts from.
    A pytest run inside a followed child measures itself: the child's own collection
    stops, unwritten."""
    drop()
    if not following():
        return
    spec = {"backend": backend, "path": os.path.abspath(path), "floor": floor, **extra}
    config.pluginmanager.register(Follow(spec, held), "pysayme-follow")


# -- the child -------------------------------------------------------------------------------


class _Child:
    """One child's collection, from its start (or its fork) to its exit."""

    def __init__(self, spec: dict, how: str, held=None):
        self.spec, self.how = spec, how
        _module(spec["backend"])  # its collector registers as it loads
        self.counters = _module("process").Counters()
        self.counters.before()
        # memray cannot start a second tracker in a forked child: it follows the fork.
        forked_memray = how == "fork" and spec["backend"] == "memray"
        self.collect = (
            None if forked_memray else COLLECTORS[spec["backend"]](spec, held)
        )
        self.done = False

    def lines(self) -> list[dict]:
        out = self.collect() if self.collect is not None else []
        record = self.counters.after(self.spec["test"])
        record.update(
            pid=os.getpid(), parent=os.getppid(), start=self.how,
            backend=self.spec["backend"],
        )  # fmt: skip
        if self.spec["backend"] == "process" or not out:
            out = self.counters.lines(__version__)
        else:
            out.append(record)
        return out

    def leave(self) -> None:
        """Write once, whatever goes wrong: following a worker never fails it."""
        if self.done:
            return
        self.done = True
        try:
            churn.append(self.spec["path"], self.lines())
        except Exception as bad:  # pylint: disable=broad-exception-caught
            if os.environ.get("REDUNDANCY_DEBUG"):
                print(f"pysayme.workers: not written: {bad!r}", file=sys.stderr)


#: Keeps `multiprocessing.util.register_after_fork`'s weak reference alive.
_ANCHOR = type("_Anchor", (), {})()


def _finalized(child: _Child) -> None:
    """`child` writes as the process ends: at exit, and as a ``multiprocessing`` worker's
    finalizers run (it leaves through ``os._exit``). A worker's bootstrap clears the
    finalizers it inherited, then runs the after-fork hooks: the hook adds it again."""
    atexit.register(child.leave)
    multiprocessing.util.Finalize(None, child.leave, exitpriority=100)
    multiprocessing.util.register_after_fork(
        _ANCHOR,
        lambda _: multiprocessing.util.Finalize(None, child.leave, exitpriority=100),
    )


def _begin(spec: dict, how: str, held=None) -> None:
    child = _Child(spec, how, held)
    _RUNNING[0] = child
    _finalized(child)


def start_child() -> None:
    """Collect in this interpreter, which a followed test spawned (``sitecustomize.py``)."""
    spec = json.loads(os.environ[ENV])
    if spec.get("backend") in BACKENDS and _RUNNING[0] is None:
        _begin(spec, "spawn")


def _forked() -> None:
    held, _HELD[0] = _HELD[0], None
    _RUNNING[0] = None  # a child of a child starts its own
    if held is None:
        return
    spec, watch = held  # pylint: disable=unpacking-non-sequence
    try:
        _begin(dict(spec), "fork", watch)
    except Exception:  # pylint: disable=broad-exception-caught
        pass  # following is never the reason a worker fails


os.register_at_fork(after_in_child=_forked)


def drop() -> None:
    """Stop this child's collection without writing it."""
    child, _RUNNING[0] = _RUNNING[0], None
    if child is not None:
        child.done = True
        stop = getattr(child.collect, "stop", None)
        if stop is not None:
            stop()


# -- what each backend collects in a child ---------------------------------------------------


class Collect:
    """A backend's collection in a child: `__call__` stops it and gives its records."""

    def __init__(self, watch, records):
        self.watch, self.records = watch, records

    def stop(self) -> None:
        if self.watch is not None:
            self.watch.stop()
            self.watch = None

    def __call__(self) -> list[dict]:
        if self.watch is None:
            return []
        watch = self.watch
        self.stop()
        return self.records(watch)


def watched(spec: dict, held, make, renew, records):
    """A backend's collection in a worker: `held`, the watch a fork inherited (of the type
    `make` returns), else ``make()`` started; ``renew(watch, test)`` drops what it held
    and scopes it to the test; ``records(watch)`` gives its facts at the end."""
    if held is not None:
        watch = held
    else:
        watch = make()
        if not watch.start():
            return None
    renew(watch, spec["test"])
    return Collect(watch, records)
