"""The gil backend (docs/efficiency/memory.md): calls that held the GIL long enough to stall
other threads. ``PYSAYME_GIL=<facts>`` and ``-p pysayme.gil`` run a heartbeat thread around
each test; a wake later than the stall threshold during which one thread at most ran is a
hold, charged to the line it was on (``gil_site``); two or more is contention (``gil``).
"""

from __future__ import annotations

import linecache
import os
import sys
import sysconfig
import threading
import time

import pytest

from . import __version__, churn, naming, workers

ENV = "PYSAYME_GIL"
BACKEND = "gil"
ABSENT = "absent"
#: The variables that set the stall threshold and the heartbeat's sleep, in milliseconds.
STALL_ENV, TICK_ENV = ENV + "_STALL_MS", ENV + "_TICK_MS"
STALL_MS, TICK_MS = 20.0, 1.0
#: The metrics a ``gil`` record measures.
METRICS = ("stalls", "stalled", "max_stall", "contended")
#: The share of a switch interval of CPU time a thread uses during a stall to have run.
RAN = 0.2
#: Files a thread's innermost frame is in while it waits with the GIL released.
PARKED = frozenset(
    os.path.join(sysconfig.get_paths()["stdlib"], name)
    for name in (
        "threading.py", "queue.py", "selectors.py", "concurrent/futures/thread.py",
        "multiprocessing/connection.py",
    )
)  # fmt: skip
#: pid -> the heartbeat a fork in that process stops and restarts.
_ACTIVE: dict = {}


def gil_enabled() -> bool:
    """Whether this interpreter runs with a GIL."""
    probe = getattr(sys, "_is_gil_enabled", None)
    return True if probe is None else bool(probe())


def free_threaded() -> bool:
    """Whether this build can run without a GIL."""
    return bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


def thread_cpu(me: int) -> dict:
    """``ident -> seconds``: the CPU time of each thread but `me`, read through Linux's
    per-thread CPU clock of its native id; none where that cannot be read."""
    out = {}
    for thread in threading.enumerate():
        if thread.ident == me or thread.native_id is None:
            continue
        try:
            out[thread.ident] = time.clock_gettime(((~thread.native_id) << 3) | 6)
        except OSError:
            continue
    return out


def settings() -> tuple:
    """``(stall, tick)`` in seconds, from `STALL_ENV` and `TICK_ENV`."""
    stall = float(os.environ.get(STALL_ENV, STALL_MS)) / 1e3
    tick = float(os.environ.get(TICK_ENV, TICK_MS)) / 1e3
    return stall, tick


class Heartbeat:  # pylint: disable=too-many-instance-attributes
    """A thread that sleeps `tick` seconds at a time and counts each wake later than
    `stall` as a stall, charged to the lines the other threads are on (`site`)."""

    def __init__(self, stall: float, tick: float):
        self.stall, self.tick = stall, tick
        self.names = naming.Names()
        self.enabled = gil_enabled()
        self.records: list = []
        self.test = ""
        self.stop_flag = threading.Event()
        self.thread: threading.Thread | None = None
        self.start_time = 0.0
        self.held: dict = {}
        self.sites: dict = {}

    def _run(self) -> None:
        tick, stall, me = self.tick, self.stall, threading.get_ident()
        held = self.held
        cpu = thread_cpu(me)
        while not self.stop_flag.is_set():
            began = time.perf_counter()
            time.sleep(tick)
            late = time.perf_counter() - began - tick
            held["ticks"] += 1
            now = thread_cpu(me)
            held["threads"] = max(held["threads"], len(now))
            if late > stall:
                self._stall(late, me, cpu, now)
            cpu = now

    def _stall(self, late: float, me: int, before: dict, now: dict) -> None:
        """Count a stall of `late` seconds: contention when two or more threads ran over
        it (from `before` to `now` they used `RAN` of a switch interval of CPU time, or
        ended), else a hold."""
        least = RAN * sys.getswitchinterval()
        ran = [i for i, t in now.items() if t - before.get(i, 0.0) >= least]
        ran += [i for i in before if i not in now]
        held = self.held
        if len(ran) > 1:
            held["contended"] += 1
            held["contended_stalled"] += late
            return
        held["stalls"] += 1
        held["stalled"] += late
        held["max_stall"] = max(held["max_stall"], late)
        self._charge(late, me, ran)

    def _charge(self, late: float, me: int, ran: list) -> None:
        """Charge a hold of `late` seconds to the line of the thread that ran (`ran`),
        else of each other thread not parked in a wait that released the GIL (`PARKED`),
        those in project or test code alone if any are."""
        frames = sys._current_frames()  # pylint: disable=protected-access
        if ran:
            chosen = [frames[i] for i in ran if i in frames]
        else:
            chosen = [
                frame for ident, frame in frames.items()
                if ident != me and frame.f_code.co_filename not in PARKED
            ]  # fmt: skip
        found = [self.site(frame) for frame in chosen]
        if any(one[3] for one in found):
            found = [one for one in found if one[3]]
        for filename, lineno, project, _ in found:
            key = self.names.key(filename, lineno)
            got = self.sites.get(key)
            if got is None:
                got = self.sites[key] = {
                    "kind": "gil_site", "line": key,
                    "source": linecache.getline(filename, lineno).strip(),
                    "project": project, "test": self.test, "count": 0, "stalled": 0.0,
                    "max_stall": 0.0,
                }  # fmt: skip
            got["count"] += 1
            got["stalled"] += late
            got["max_stall"] = max(got["max_stall"], late)

    def site(self, frame) -> tuple:
        """``(filename, lineno, project, scoped)``: the innermost project frame from
        `frame` out, else the innermost test frame, else `frame` itself; whether it is
        project code, and whether it is project or test code."""
        scoped = None
        at = frame
        while at is not None:
            name = at.f_code.co_filename
            if self.names.project(name):
                return name, at.f_lineno, True, True
            if scoped is None and self.names.scoped(name):
                scoped = at
            at = at.f_back
        found = scoped or frame
        return found.f_code.co_filename, found.f_lineno, False, scoped is not None

    def _start_thread(self) -> None:
        self.stop_flag.clear()
        self.thread = threading.Thread(
            target=self._run, name="pysayme-gil", daemon=True
        )
        self.thread.start()

    def pause(self) -> None:
        """Stop the thread (for a fork, or at the end of a test)."""
        thread, self.thread = self.thread, None
        if thread is not None:
            self.stop_flag.set()
            thread.join()

    def resume(self) -> None:
        """Start the thread again after a fork, in the parent."""
        if self.thread is None:
            self._start_thread()

    def begin(self, test: str) -> None:
        """Measure for `test` from now on."""
        self.test = test
        self.sites = {}
        self.held = {"ticks": 0, "threads": 0, "stalls": 0, "contended": 0}
        self.held.update(stalled=0.0, max_stall=0.0, contended_stalled=0.0)
        self.start_time = time.perf_counter()
        if self.enabled:
            _ACTIVE[os.getpid()] = self
            self._start_thread()

    def end(self) -> dict:
        """Stop measuring; the test's ``gil`` record, its ``gil_site`` records kept."""
        self.pause()
        _ACTIVE.pop(os.getpid(), None)
        record = {
            "kind": "gil", "test": self.test,
            "wall": time.perf_counter() - self.start_time,
            "switch_interval": sys.getswitchinterval(), "gil_enabled": self.enabled,
            "free_threaded": free_threaded(),
        }  # fmt: skip
        for k in ("ticks", "threads", *METRICS, "contended_stalled"):
            record[k] = self.held[k] if self.enabled else ABSENT
        self.records.append(record)
        self.records.extend(self.sites.values())
        return record

    def lines(self, tool: str) -> list[dict]:
        state = "sampled" if self.enabled else ABSENT
        head = churn.run_header(
            tool, BACKEND, 0, {}, churn.exactness(dict.fromkeys(METRICS, state)),
            METRICS, threshold=self.stall, tick=self.tick,
            switch_interval=sys.getswitchinterval(), gil_enabled=self.enabled,
        )  # fmt: skip
        return [head, *self.records]


def _around_fork(step: str):
    """A fork hook calling `step` (``pause`` or ``resume``) of this process's heartbeat."""

    def hook() -> None:
        beat = _ACTIVE.get(os.getpid())
        if beat is not None:
            getattr(beat, step)()

    return hook


os.register_at_fork(
    before=_around_fork("pause"), after_in_parent=_around_fork("resume")
)


class Plugin:
    """The heartbeat around each test; the facts appended to `path` when the session
    ends."""

    def __init__(self, path: str, _floor: int = 0):
        self.path = path
        self.heartbeat = Heartbeat(*settings())

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(
        self, item, nextitem
    ):  # pylint: disable=unused-argument
        self.heartbeat.begin(item.nodeid)
        try:
            yield
        finally:
            self.heartbeat.end()

    def pytest_sessionfinish(self, session):  # pylint: disable=unused-argument
        if self.heartbeat.records:  # not an xdist controller: its workers ran the tests
            churn.append(self.path, self.heartbeat.lines(__version__))


def pytest_configure(config):
    made = churn.configure(config, ENV, 0, Plugin, "pysayme-gil")
    if made is not None:
        stall, tick = settings()
        workers.register(config, BACKEND, made.path, stall=stall, tick=tick)


class Worker:
    """A worker process's heartbeat over its life: `__call__` stops it and gives its
    records, its ``gil`` record naming its ``pid`` and ``parent``."""

    def __init__(self, spec: dict):
        self.heartbeat = Heartbeat(spec["stall"], spec["tick"])
        self.heartbeat.begin(spec["test"])

    def stop(self) -> None:
        self.heartbeat.pause()

    def __call__(self) -> list[dict]:
        record = self.heartbeat.end()
        record.update(pid=os.getpid(), parent=os.getppid())
        return self.heartbeat.lines(__version__)


@workers.collector(BACKEND)
def child(spec: dict, held):  # pylint: disable=unused-argument
    """A worker's heartbeat, started afresh: a fork leaves no thread behind."""
    return Worker(spec)
