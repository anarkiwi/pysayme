"""The process backend of the memory facts (docs/churn.md): what each test cost the process.

``PYSAYME_PROCESS=<facts>`` and ``-p pysayme.process`` read three counters around each test
(setup, call and teardown) and write one ``process`` record per test:

- **Page faults**: minor and major, the difference of ``getrusage(RUSAGE_SELF)`` across
  the test. A minor fault maps a page already in memory (a new allocation touched for the
  first time); a major one reads it from disk.
- **Resident memory**: the resident set at the test's start and end, and its high-water
  mark during the test. On Linux the mark is reset before the test by writing ``5`` to
  ``/proc/self/clear_refs`` and read after it as ``VmHWM`` in ``/proc/self/status``. Where
  either cannot be done, the mark is ``absent``.
- **Children**: ``getrusage(RUSAGE_CHILDREN)``: the page faults of the child processes that
  ended and were waited for during the test (``children_minor_faults``,
  ``children_major_faults``), and the largest resident high-water mark of any child waited
  for so far in the session (``children_maxrss``, not the test's own: the kernel keeps one
  maximum). A worker still running when the test ends is counted in a later test.
- **The malloc arena**: glibc's ``mallinfo2()`` after the test, through ``ctypes``: the
  bytes the arena holds from the system (``arena``), in use (``in_use``), free within it
  (``free``), mapped apart (``mapped``) and releasable at its top (``releasable``), and how
  the arena grew over the test. ``absent`` where the C library is not glibc 2.33 or later.

The counters are the whole process's, every thread's. A test's worker processes write
``process`` records of their own, with their ``parent`` pid (`pysayme.workers`). Each
worker of an xdist run writes its own records. ``churn report`` joins them by test id
with the memray backend's ``test`` records.
"""

from __future__ import annotations

import ctypes
import resource

import pytest

from . import __version__, churn, workers

ENV = "PYSAYME_PROCESS"
BACKEND = "process"
ABSENT = "absent"
_CLEAR = "/proc/self/clear_refs"
_STATUS = "/proc/self/status"
#: The fields of glibc's ``struct mallinfo2``, in order, and the names they are written as.
_FIELDS = (
    "arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks",
    "uordblks", "fordblks", "keepcost",
)  # fmt: skip
MALLOC = {
    "arena": "arena", "uordblks": "in_use", "fordblks": "free", "hblkhd": "mapped",
    "keepcost": "releasable",
}  # fmt: skip


class _Mallinfo2(ctypes.Structure):  # pylint: disable=too-few-public-methods
    _fields_ = [(name, ctypes.c_size_t) for name in _FIELDS]


def _mallinfo2():
    """glibc's ``mallinfo2``, or None."""
    try:
        function = ctypes.CDLL(None).mallinfo2
    except (AttributeError, OSError):
        return None
    function.restype = _Mallinfo2
    function.argtypes = []
    return function


def status() -> dict:
    """``VmRSS`` and ``VmHWM`` of this process, in bytes; none that cannot be read."""
    out = {}
    try:
        with open(_STATUS, encoding="ascii") as lines:
            for line in lines:
                name, _, value = line.partition(":")
                if name in ("VmRSS", "VmHWM"):
                    out[name] = int(value.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return out


def reset_peak() -> bool:
    """Reset this process's resident high-water mark to its resident set now; whether it
    could be."""
    try:
        with open(_CLEAR, "w", encoding="ascii") as out:
            out.write("5")
    except OSError:
        return False
    return True


class Counters:
    """The counters of one process, read around each test."""

    def __init__(self):
        self.mallinfo = _mallinfo2()
        self.records: list = []
        self.held: dict = {}

    def malloc(self) -> dict | None:
        if self.mallinfo is None:
            return None
        got = self.mallinfo()
        return {name: int(getattr(got, field)) for field, name in MALLOC.items()}

    def before(self) -> None:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        reset = reset_peak()
        self.held = {
            "minor": usage.ru_minflt, "major": usage.ru_majflt, "reset": reset,
            "rss": status().get("VmRSS"), "malloc": self.malloc(),
            "children_minor": children.ru_minflt, "children_major": children.ru_majflt,
        }  # fmt: skip

    def after(self, test: str) -> dict:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        now = status()
        held = self.held
        malloc = self.malloc()
        peak = now.get("VmHWM") if held["reset"] else None
        record = {
            "kind": "process", "test": test,
            "minor_faults": usage.ru_minflt - held["minor"],
            "major_faults": usage.ru_majflt - held["major"],
            "rss_start": _or_absent(held["rss"]), "rss_end": _or_absent(now.get("VmRSS")),
            "rss_peak": _or_absent(peak), "malloc": ABSENT,
            "children_minor_faults": children.ru_minflt - held["children_minor"],
            "children_major_faults": children.ru_majflt - held["children_major"],
            "children_maxrss": children.ru_maxrss * 1024,
        }  # fmt: skip
        if malloc is not None:
            grown = (
                malloc["arena"] - held["malloc"]["arena"] if held["malloc"] else None
            )
            record["malloc"] = {**malloc, "arena_grown": _or_absent(grown)}
        self.records.append(record)
        return record

    def exactness(self) -> dict:
        """What this process can say of each metric: the resident mark and the arena
        only where they can be read."""
        rss = "exact" if reset_peak() and "VmHWM" in status() else ABSENT
        return churn.exactness(
            {
                "faults": "exact",  # the whole process, every thread
                "rss_peak": rss,
                "arena": "exact" if self.mallinfo is not None else ABSENT,
            }
        )

    def lines(self, tool: str) -> list[dict]:
        head = {
            "kind": "run", "schema": churn.SCHEMA, "tool": tool,
            "versions": churn.versions(), "backend": BACKEND, "floor": 0, "caps": {},
            "exactness": self.exactness(), "metrics": ["faults", "rss_peak", "arena"],
        }  # fmt: skip
        return [head, *self.records]


def _or_absent(value):
    return ABSENT if value is None else value


class Plugin:
    """The counters around each test; the facts appended to `path` when the session
    ends."""

    def __init__(self, path: str, _floor: int = 0):
        self.path = path
        self.counters = Counters()

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(
        self, item, nextitem
    ):  # pylint: disable=unused-argument
        self.counters.before()
        try:
            yield
        finally:
            self.counters.after(item.nodeid)

    def pytest_sessionfinish(self, session):  # pylint: disable=unused-argument
        if self.counters.records:  # not an xdist controller: its workers ran the tests
            churn.append(self.path, self.counters.lines(__version__))


def pytest_configure(config):
    made = churn.configure(config, ENV, 0, Plugin, "pysayme-process")
    if made is not None:
        workers.register(config, BACKEND, made.path)


@workers.collector(BACKEND)
def child(spec: dict, held):  # pylint: disable=unused-argument
    """A worker's counters are `pysayme.workers`' own: nothing more to collect."""
    return None
