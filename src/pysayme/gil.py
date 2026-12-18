"""The gil backend (docs/efficiency/memory.md): calls that held the GIL, and threads queued
behind it. A heartbeat thread around each test charges a late wake through which one thread
ran to its line (``gil_site``), and every sample classes each thread as running, queued,
parked or waiting for the GIL, charging waits to their lines (``gil_wait_site``)."""

from __future__ import annotations

import ctypes
import linecache
import os
import platform
import sys
import sysconfig
import threading
import time

import pytest

from . import __version__, churn, naming, workers

ENV = "PYSAYME_GIL"
BACKEND = "gil"
ABSENT = "absent"
#: The sampler this module runs, as a ``run`` header names it (`pysayme.pyspy` the other).
SAMPLER = "heartbeat"
#: The variables that set the stall threshold, tick and sample interval, in milliseconds.
STALL_ENV, TICK_ENV, SAMPLE_ENV = (
    ENV + "_STALL_MS",
    ENV + "_TICK_MS",
    ENV + "_SAMPLE_MS",
)
STALL_MS, TICK_MS, SAMPLE_MS = 20.0, 1.0, 10.0
#: The metrics a ``gil`` record measures.
METRICS = ("stalls", "stalled", "max_stall", "contended", "gil_waiting", "serialized")
#: The rest of a ``gil`` record's counts, ``absent`` with the metrics without a GIL.
COUNTS = (
    "ticks", "threads", "contended_stalled", "samples", "python_cpu", "running", "queued",
    "parked",
)  # fmt: skip
#: The share of a switch interval of CPU time a thread uses during a stall to have run.
RAN = 0.2
#: The most CPU, in threads' worth, of a sample with one thread running (reads straddle it).
ONE = 1.25
#: The futex syscall's number, which a thread waiting for the GIL or a lock blocks in.
FUTEX = {"x86_64": 202, "aarch64": 98}.get(platform.machine())
#: Files a thread's innermost frame is in while it waits with the GIL released.
PARKED = frozenset(
    os.path.join(sysconfig.get_paths()["stdlib"], name)
    for name in (
        "threading.py", "queue.py", "selectors.py", "concurrent/futures/thread.py",
        "multiprocessing/connection.py",
    )
)  # fmt: skip
#: libc, called with the GIL held.
LIBC = ctypes.PyDLL(None)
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


def read_held(path: str) -> str:
    """The start of a small file read with the GIL held (``PyDLL``), so a sample costs the
    threads it watches no GIL handoffs; ``""`` where it cannot be read."""
    fd = LIBC.open(path.encode(), os.O_RDONLY)
    if fd < 0:
        return ""
    buffer = ctypes.create_string_buffer(256)
    try:
        got = LIBC.read(fd, buffer, len(buffer))
    finally:
        LIBC.close(fd)
    return buffer.raw[: max(got, 0)].decode("ascii", "replace")


def schedstat(native_id: int) -> tuple:
    """``(cpu, queued)`` seconds of a thread of this process: run, and waited runnable
    for a CPU; ``(None, None)`` where unread."""
    try:
        got = read_held(f"/proc/self/task/{native_id}/schedstat").split()[:2]
        cpu, queued = (int(n) / 1e9 for n in got)
    except ValueError:
        return None, None
    return cpu, queued


def task_state(native_id: int) -> tuple:
    """``(cpu, queued, syscall)`` of a thread of this process: the seconds it has run and
    waited runnable for a CPU (``schedstat``), and the syscall it is blocked in (None
    while it runs or where unread); None for all three where the thread cannot be read.
    """
    cpu, queued = schedstat(native_id)
    if cpu is None:
        return None, None, None
    call = read_held(f"/proc/self/task/{native_id}/syscall").split()
    return cpu, queued, int(call[0]) if call and call[0].isdigit() else None


def settings() -> tuple:
    """``(stall, tick, sample)`` in seconds, from `STALL_ENV`, `TICK_ENV` and
    `SAMPLE_ENV`."""
    return tuple(
        float(os.environ.get(env, default)) / 1e3
        for env, default in (
            (STALL_ENV, STALL_MS), (TICK_ENV, TICK_MS), (SAMPLE_ENV, SAMPLE_MS)
        )
    )  # fmt: skip


def parked(frame, call) -> bool:
    """Whether a thread on `frame`, blocked in syscall `call` (`task_state`), waits with
    the GIL released (`parked_in`)."""
    return parked_in(frame.f_code.co_filename, call)


def parked_in(filename: str, call) -> bool:
    """Whether a thread whose innermost frame is in `filename`, blocked in syscall `call`
    (None while it runs or where unread), waits with the GIL released: in a
    standard-library wait (`PARKED`), or in a syscall other than the futex a GIL wait
    blocks in."""
    if filename in PARKED:
        return True
    return None not in (call, FUTEX) and call != FUTEX


def pick_site(names, frames) -> tuple:
    """``(filename, lineno, project, scoped)`` of `frames` (``(filename, lineno)``,
    innermost first): the innermost project frame, else the innermost test frame, else the
    innermost; whether it is project code, and whether it is project or test code."""
    scoped = innermost = None
    for name, lineno in frames:
        if names.project(name):
            return name, lineno, True, True
        if innermost is None:
            innermost = (name, lineno)
        if scoped is None and names.scoped(name):
            scoped = (name, lineno)
    found = scoped or innermost
    return found[0], found[1], False, scoped is not None


def site_record(names, sites: dict, kind: str, at: tuple, project, test: str) -> dict:
    """The `kind` record of line `at` (``(filename, lineno)``) and `test` in `sites` (by
    its line key), made on first use."""
    key = names.key(*at)
    got = sites.get(key)
    if got is None:
        got = sites[key] = {
            "kind": kind, "line": key, "source": linecache.getline(*at).strip(),
            "project": project, "test": test,
        }  # fmt: skip
    return got


def wait(names, sites: dict, frames, rest: float, test: str) -> None:
    """Charge `rest` seconds waited for the GIL to the line `pick_site` picks of `frames`
    (``gil_wait_site``)."""
    filename, lineno, project, _ = pick_site(names, frames)
    got = site_record(names, sites, "gil_wait_site", (filename, lineno), project, test)
    got["samples"] = got.get("samples", 0) + 1
    got["waited"] = got.get("waited", 0.0) + rest


def chain(frame):
    """``(filename, lineno)`` of `frame` and each frame it was called from."""
    while frame is not None:
        yield frame.f_code.co_filename, frame.f_lineno
        frame = frame.f_back


class Heartbeat:  # pylint: disable=too-many-instance-attributes
    """A thread that sleeps `tick` seconds at a time and counts each wake later than
    `stall` as a stall, charged to the lines the other threads are on (`site`); every
    `sample` seconds it classes the other threads (`_sample`)."""

    def __init__(self, stall: float, tick: float, sample: float = SAMPLE_MS / 1e3):
        self.stall, self.tick, self.sample = stall, tick, sample
        self.names = naming.Names()
        self.enabled = gil_enabled()
        self.records: list = []
        self.test = ""
        self.failed = False
        self.stop_flag = threading.Event()
        self.thread: threading.Thread | None = None
        self.start_time = self.start_cpu = 0.0
        self.held: dict = {}
        self.sites: dict = {}
        self.waits: dict = {}
        self.sched: dict = {}
        self.first: dict = {}
        self.last: dict = {}

    def _run(self) -> None:
        """Tick until stopped, the last tick measured too. A tick's lateness runs from the
        last wake, so a hold that began while this thread read clocks or ``/proc`` (which
        releases the GIL) counts; the time this thread waited for a CPU is the host's, and
        is taken off it."""
        tick, stall, me = self.tick, self.stall, threading.get_ident()
        native = threading.get_native_id()
        held = self.held
        woke = sampled_at = time.perf_counter()
        queued = schedstat(native)[1] or 0.0
        cpu = thread_cpu(me)
        for ident, used in cpu.items():
            self.first.setdefault(ident, used)
        stopped = False
        while not stopped:
            began, was_queued = woke, queued
            time.sleep(tick)
            stopped = self.stop_flag.is_set()
            woke = time.perf_counter()
            queued = schedstat(native)[1] or was_queued
            late = woke - began - tick - (queued - was_queued)
            held["ticks"] += 1
            now = thread_cpu(me)
            self.last.update(now)
            held["threads"] = max(held["threads"], len(now))
            if late > stall:
                self._stall(late, me, cpu, now)
            if woke - sampled_at >= self.sample:
                self._sample(woke - sampled_at, me)
                sampled_at = woke
            cpu = now

    def _threads(self, me: int, span: float) -> list:
        """``(ident, frame, used, queued, syscall)`` of each thread but `me` over the last
        `span` seconds: the CPU it used and its wait for a CPU since the last call, each
        within `span`."""
        frames = sys._current_frames()  # pylint: disable=protected-access
        before, self.sched = self.sched, {}
        seen = []
        for thread in threading.enumerate():
            frame = frames.get(thread.ident)
            if thread.ident == me or frame is None or thread.native_id is None:
                continue
            cpu, queued, call = task_state(thread.native_id)
            if cpu is None:
                continue
            self.sched[thread.ident] = (cpu, queued)
            was = before.get(thread.ident, (0.0, 0.0))
            used = min(max(cpu - was[0], 0.0), span)
            queued = min(max(queued - was[1], 0.0), span - used)
            seen.append((thread.ident, frame, used, queued, call))
        return seen

    def _sample(self, span: float, me: int) -> None:
        """Class each other thread's last `span` seconds: CPU ``running``, runnable
        ``queued``, the rest ``parked`` (`parked`), else ``gil_waiting`` (charged to its
        line) when another thread ran. ``serialized``: two or more threads ran or waited
        and at most `ONE` thread's worth of CPU was used."""
        if not self.sched:  # the first sample after a start reads where threads stand
            self._threads(me, 0.0)
            return
        least = RAN * sys.getswitchinterval()
        seen = self._threads(me, span)
        ran = {ident for ident, _, used, _, _ in seen if used >= least}
        held = self.held
        held["samples"] += 1
        waiting = []
        for ident, frame, used, queued, call in seen:
            held["running"] += used
            held["queued"] += queued
            rest = span - used - queued
            if parked(frame, call):
                held["parked"] += rest
            elif ran - {ident}:
                held["gil_waiting"] += rest
                if rest >= least:
                    waiting.append((ident, frame, rest))
        wanting = ran | {ident for ident, _, _ in waiting}
        if len(wanting) > 1 and sum(one[2] for one in seen) <= ONE * span:
            held["serialized"] += span
        for _, frame, rest in waiting:
            wait(self.names, self.waits, chain(frame), rest, self.test)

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
        else of each other thread not in a wait that released the GIL (`parked`), those
        in project or test code alone if any are."""
        frames = sys._current_frames()  # pylint: disable=protected-access
        if ran:
            chosen = [frames[i] for i in ran if i in frames]
        else:
            chosen = [
                frames[t.ident] for t in threading.enumerate()
                if t.ident != me and t.ident in frames and t.native_id is not None
                and not parked(frames[t.ident], task_state(t.native_id)[2])
            ]  # fmt: skip
        found = [self.site(frame) for frame in chosen]
        if any(one[3] for one in found):
            found = [one for one in found if one[3]]
        for filename, lineno, project, _ in found:
            got = site_record(
                self.names,
                self.sites,
                "gil_site",
                (filename, lineno),
                project,
                self.test,
            )
            got["count"] = got.get("count", 0) + 1
            got["stalled"] = got.get("stalled", 0.0) + late
            got["max_stall"] = max(got.get("max_stall", 0.0), late)

    def site(self, frame) -> tuple:
        """`pick_site` of the frames from `frame` out."""
        return pick_site(self.names, chain(frame))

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
        self.test, self.failed = test, False
        self.sites, self.waits, self.sched, self.first, self.last = {}, {}, {}, {}, {}
        self.held = {
            "ticks": 0,
            "threads": 0,
            "stalls": 0,
            "contended": 0,
            "samples": 0,
        }
        self.held.update(stalled=0.0, max_stall=0.0, contended_stalled=0.0)
        self.held.update(running=0.0, queued=0.0, parked=0.0, gil_waiting=0.0)
        self.held["serialized"] = 0.0
        self.enabled = gil_enabled()
        self.start_time, self.start_cpu = time.perf_counter(), time.process_time()
        if self.enabled:
            _ACTIVE[os.getpid()] = self
            self._start_thread()

    def end(self) -> dict:
        """Stop measuring; the test's ``gil`` record, its ``gil_site`` records kept."""
        self.pause()
        _ACTIVE.pop(os.getpid(), None)
        wall = time.perf_counter() - self.start_time
        cpu = time.process_time() - self.start_cpu
        self.held["python_cpu"] = sum(
            max(used - self.first.get(ident, 0.0), 0.0)
            for ident, used in self.last.items()
        )
        record = {
            "kind": "gil", "test": self.test, "wall": wall, "cpu": cpu,
            "parallelism": cpu / wall if wall > 0 else 0.0,
            "switch_interval": sys.getswitchinterval(),
            "gil_enabled": self.enabled or gil_enabled(), "free_threaded": free_threaded(),
            "failed": self.failed,
        }  # fmt: skip
        for k in (*METRICS, *COUNTS):
            record[k] = self.held[k] if self.enabled else ABSENT
        self.records.append(record)
        self.records.extend(self.sites.values())
        self.records.extend(self.waits.values())
        return record

    def lines(self, tool: str) -> list[dict]:
        state = "sampled" if self.enabled else ABSENT
        head = churn.run_header(
            tool, BACKEND, 0, {}, churn.exactness(dict.fromkeys(METRICS, state)),
            METRICS, sampler=SAMPLER, threshold=self.stall, tick=self.tick, sample=self.sample,
            switch_interval=sys.getswitchinterval(), gil_enabled=self.enabled,
            free_threaded=free_threaded(),
            python={"version": platform.python_version(), "executable": sys.executable},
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

    def pytest_runtest_logreport(self, report):
        """A failed setup, call or teardown marks the test's record ``failed``."""
        if report.failed:
            self.heartbeat.failed = True

    def pytest_sessionfinish(self, session):  # pylint: disable=unused-argument
        if self.heartbeat.records:  # not an xdist controller: its workers ran the tests
            churn.append(self.path, self.heartbeat.lines(__version__))


def pytest_configure(config):
    made = churn.configure(config, ENV, 0, Plugin, "pysayme-gil")
    if made is not None:
        stall, tick, sample = settings()
        workers.register(
            config, BACKEND, made.path, stall=stall, tick=tick, sample=sample
        )


class Worker:
    """A worker process's heartbeat over its life: `__call__` stops it and gives its
    records, its ``gil`` record naming its ``pid`` and ``parent``."""

    def __init__(self, spec: dict):
        self.heartbeat = Heartbeat(
            spec["stall"], spec["tick"], spec.get("sample", SAMPLE_MS / 1e3)
        )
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
