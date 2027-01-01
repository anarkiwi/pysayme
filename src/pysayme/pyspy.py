"""The gil backend's py-spy sampler (docs/efficiency/memory.md#the-py-spy-sampler).

py-spy starts pytest and reads its threads' stacks from outside (`collect`), `States`
reads their CPU, runnable time and syscall from ``/proc``, `Plugin` writes each test's
span, and `records` classes the samples per test as `pysayme.gil.Heartbeat` does.
"""

from __future__ import annotations

import bisect
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from tqdm import tqdm

from . import churn, gil, naming, recovery

#: The variable naming the run directory the plugin writes its spans to.
ENV = "PYSAYME_GIL_PYSPY"
SAMPLER = "py-spy"
SAMPLERS = (gil.SAMPLER, SAMPLER)
INSTALL = "pip install 'pysayme[gil]'"
#: The files of a run directory: the plugin's spans, the ``/proc`` samples, py-spy's trace.
SPANS, STATES, TRACE = "spans.jsonl", "states.npy", "trace.json"
#: The clock mark's function, and its length: sample intervals, at least seconds.
MARK = "pysayme_pyspy_mark"
MARK_INTERVALS, MARK_MIN = 20, 0.2
#: A thread's ``/proc`` sample: time, native id, CPU and runnable ns, syscall or a code.
STATE = np.dtype(
    [("t", "f8"), ("tid", "i8"), ("run", "i8"), ("wait", "i8"), ("call", "i4")]
)
RUNNING, UNREAD = -1, -2
SCOPE = "/proc/sys/kernel/yama/ptrace_scope"
CAP_SYS_PTRACE = 19
#: The ``gil`` record's fields only the heartbeat measures.
HEARTBEAT_ONLY = (
    "stalls", "stalled", "max_stall", "contended", "ticks", "contended_stalled"
)  # fmt: skip
FIX = (
    "run with CAP_SYS_PTRACE (docker run --cap-add SYS_PTRACE) and kernel.yama.ptrace_scope "
    "at 0 or 1, or use --sampler heartbeat"
)
XDIST = (
    "pysayme: --sampler py-spy samples the pytest process alone: run without xdist "
    "workers (-n 0, or -p no:xdist), or use --sampler heartbeat"
)


def executable() -> str | None:
    """The py-spy beside this interpreter, else on ``PATH``; None where neither is."""
    beside = Path(sys.executable).parent / "py-spy"
    return str(beside) if beside.is_file() else shutil.which("py-spy")


def rate(sample: float) -> int:
    """py-spy's samples per second for a sample interval of `sample` seconds."""
    return max(1, round(1 / sample))


def _scope():
    try:
        return int(Path(SCOPE).read_text(encoding="ascii"))
    except (OSError, ValueError):
        return None


def _capable() -> bool:
    """Whether this process holds CAP_SYS_PTRACE."""
    for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
        if line.startswith("CapEff:"):
            return bool(int(line.split()[1], 16) >> CAP_SYS_PTRACE & 1)
    return False


def problem(pyspy: str, python: str) -> str:
    """Why py-spy cannot read a process it starts here, with the fix; ``""`` when it can.
    Reads the ptrace scope, then runs py-spy on a short sleep of `python`."""
    scope = _scope()
    if scope == 3:
        return (
            "ptrace is disabled on this host (kernel.yama.ptrace_scope = 3, lifted only "
            "by a reboot): py-spy cannot read the test process; use --sampler heartbeat"
        )
    if scope == 2 and not _capable():
        return (
            "kernel.yama.ptrace_scope = 2 lets only a process with CAP_SYS_PTRACE read "
            f"another: {FIX}"
        )
    with tempfile.TemporaryDirectory(prefix="pysayme-pyspy-") as tmp:
        probe = [
            pyspy, "record", "--idle", "--nonblocking", "-r", "50", "-f", "raw",
            "-o", os.path.join(tmp, "probe.txt"), "--",
            python, "-c", "import time; time.sleep(0.3)",
        ]  # fmt: skip
        try:
            done = subprocess.run(
                probe, capture_output=True, text=True, timeout=60, check=False
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return f"py-spy could not run ({error})"
    said = (done.stdout + done.stderr).strip()
    count = said.partition("Samples: ")[2].partition(" ")[0].strip()
    if done.returncode == 0 and count.isdecimal() and int(count) > 0:
        return ""
    last = said.splitlines()[-1] if said else f"exit {done.returncode}"
    return (
        f"py-spy could not read a process it started ({last}): ptrace is blocked here, "
        f"by a seccomp profile or a missing CAP_SYS_PTRACE; {FIX}"
    )


def xdist(args) -> bool:
    """Whether pytest `args` ask for xdist workers (``-n``/``--numprocesses`` but 0)."""
    args = list(args)
    for at, arg in enumerate(args):
        value = None
        if arg in ("-n", "--numprocesses"):
            value = args[at + 1] if at + 1 < len(args) else ""
        elif arg.startswith("--numprocesses="):
            value = arg.split("=", 1)[1]
        elif arg.startswith("-n") and not arg.startswith("--"):
            value = arg[2:]
        if value is not None and value.strip() != "0":
            return True
    return False


# -- the pytest process -----------------------------------------------------------------------


def pysayme_pyspy_mark(seconds: float) -> tuple:
    """Sleep `seconds` in a frame py-spy sees; ``(start, end)`` on the monotonic clock."""
    start = time.monotonic()
    time.sleep(seconds)
    return start, time.monotonic()


class Plugin:
    """Each test's span on the monotonic clock, its CPU time and outcome, written to the
    run directory's `SPANS`; a clock mark at the session's start and end."""

    def __init__(self, run: str, sample: float):
        self.journal = recovery.Journal()
        self.path = os.path.join(run, SPANS)
        self.mark = max(MARK_INTERVALS * sample, MARK_MIN)
        self.failed = False

    def write(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as out:
            out.write(json.dumps(record) + "\n")

    def marked(self) -> None:
        start, end = pysayme_pyspy_mark(self.mark)
        self.write({"kind": "mark", "start": start, "end": end})

    def session(self) -> None:
        self.write(
            {"kind": "session", "pid": os.getpid(), "switch_interval": sys.getswitchinterval(),
             "gil_enabled": gil.gil_enabled(), "free_threaded": gil.free_threaded(),
             "python": {"version": platform.python_version(), "executable": sys.executable}}
        )  # fmt: skip
        self.marked()

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(
        self, item, nextitem
    ):  # pylint: disable=unused-argument
        self.journal.begin(item.nodeid)
        self.failed = False
        enabled = gil.gil_enabled()
        start, cpu = time.monotonic(), time.process_time()
        try:
            yield
        finally:
            self.write(
                {"kind": "test", "test": item.nodeid, "start": start,
                 "end": time.monotonic(), "cpu": time.process_time() - cpu,
                 "gil_enabled": enabled or gil.gil_enabled(), "failed": self.failed}
            )  # fmt: skip
            self.journal.finish()

    def pytest_runtest_logreport(self, report):
        if report.failed:
            self.failed = True

    def pytest_sessionfinish(
        self, session, exitstatus
    ):  # pylint: disable=unused-argument
        self.marked()
        self.write({"kind": "end", "exitstatus": int(exitstatus)})


def pytest_configure(config):
    run = os.environ.get(ENV)
    if not run:
        return
    if getattr(config.option, "numprocesses", None):
        raise pytest.UsageError(XDIST)
    made = Plugin(run, gil.settings()[2])
    config.pluginmanager.register(made, "pysayme-gil-pyspy")
    made.session()


# -- outside the process: /proc ---------------------------------------------------------------


def _read(path: str) -> str:
    try:
        with open(path, encoding="ascii") as f:
            return f.read()
    except OSError:
        return ""


def proc_sample(pid: int, at: float) -> list:
    """One `STATE` row per thread of `pid`, read from ``/proc`` at time `at`."""
    rows = []
    try:
        tids = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return rows
    for tid in tids:
        task = f"/proc/{pid}/task/{tid}/"
        sched = _read(task + "schedstat").split()
        if len(sched) < 2:
            continue
        call = _read(task + "syscall").split()
        code = UNREAD
        if call:
            code = int(call[0]) if call[0].isdigit() else RUNNING
        rows.append((at, int(tid), int(sched[0]), int(sched[1]), code))
    return rows


def spans_of(run: str) -> list[dict]:
    """The records the plugin wrote to run directory `run`."""
    return [json.loads(line) for line in _read(os.path.join(run, SPANS)).splitlines()]


class States(threading.Thread):
    """Reads the pytest process's threads from ``/proc`` every `sample` seconds, from
    the plugin's ``session`` record (its pid) until stopped or the process ends."""

    def __init__(self, run: str, sample: float):
        super().__init__(name="pysayme-pyspy-states", daemon=True)
        self.run_dir, self.sample = run, sample
        self.rows: list = []
        self.done = threading.Event()

    def _pid(self):
        found = [r["pid"] for r in spans_of(self.run_dir) if r["kind"] == "session"]
        return found[0] if found else None

    def run(self) -> None:
        pid = None
        while pid is None and not self.done.wait(self.sample):
            pid = self._pid()
        while pid is not None and not self.done.is_set():
            got = proc_sample(pid, time.monotonic())
            if not got:
                break
            self.rows.extend(got)
            self.done.wait(self.sample)

    def stop(self) -> np.ndarray:
        """Stop reading; the samples as a `STATE` array."""
        self.done.set()
        self.join()
        return np.array(self.rows, dtype=STATE)


def _elapsed(began: float) -> str:
    return f"{time.monotonic() - began:.1f} s"


def command(pyspy: str, trace: str, per_second: int, python: str, args) -> list:
    """The py-spy command that starts pytest under `python` with the plugin loaded."""
    return [
        pyspy, "record", "--idle", "--threads", "--nonblocking", "--full-filenames",
        "-r", str(per_second), "-f", "chrometrace", "-o", trace, "--",
        python, "-m", "pytest", "-p", __name__, *args,
    ]  # fmt: skip


def collect(pyspy: str, python: str, args, env: dict, facts: str, sample: float):
    """Run pytest `args` under py-spy with `States` beside it, then parse (`main`, under
    `python`) into `facts`. A `subprocess.CompletedProcess` whose ``returncode`` is
    pytest's exit status, 2 where the parse failed."""
    per_second = rate(sample)
    with tempfile.TemporaryDirectory(prefix="pysayme-pyspy-") as run:
        env = {**env, ENV: run, gil.SAMPLE_ENV: str(sample * 1e3)}
        env.pop(gil.ENV, None)
        began = time.monotonic()
        print(f"pysayme: record: py-spy at {per_second} samples/s", file=sys.stderr)
        states = States(run, sample)
        states.start()
        done = subprocess.run(
            command(pyspy, os.path.join(run, TRACE), per_second, python, args),
            env=env,
            check=False,
        )
        rows = states.stop()
        np.save(os.path.join(run, STATES), rows)
        print(
            f"pysayme: record: done in {_elapsed(began)}, {len(rows)} thread states",
            file=sys.stderr,
        )
        status = done.returncode
        for record in spans_of(run):
            if record["kind"] == "end":
                status = record["exitstatus"]
        began = time.monotonic()
        print("pysayme: parse: py-spy's stacks and the thread states", file=sys.stderr)
        parsed = subprocess.run(
            [python, "-m", __name__, run, os.path.abspath(facts)], env=env, check=False
        )
        print(f"pysayme: parse: done in {_elapsed(began)}", file=sys.stderr)
    return subprocess.CompletedProcess(done.args, 2 if parsed.returncode else status)


# -- parse ------------------------------------------------------------------------------------


def stacks(events: list) -> dict:
    """``native thread id -> (times, stacks)`` of a py-spy ``--threads`` chrometrace: a
    thread's stack, ``(filename, lineno, name)`` innermost first, from each time (seconds,
    py-spy's clock) it changed. A ``B`` event enters a frame, an ``E`` leaves one."""
    held: dict = {}
    out: dict = {}
    for event in events:
        frames = held.setdefault(event["tid"], [])
        if event["ph"] == "B":
            args = event.get("args", {})
            frames.append(
                (args.get("filename", ""), args.get("line") or 0, event["name"])
            )
        elif frames:
            frames.pop()
        title, _, thread = (frames[0][2] if frames else "").partition(" (")
        ident, closed, _ = thread.partition(")")
        if title != "thread" or not closed or not ident.isdecimal():
            continue
        times, seen = out.setdefault(int(ident), ([], []))
        at, stack = event["ts"] / 1e6, tuple(reversed(frames[1:]))
        if times and times[-1] == at:
            seen[-1] = stack
        else:
            times.append(at)
            seen.append(stack)
    return out


def stack_at(timeline: tuple, at: float) -> tuple:
    """The stack a ``(times, stacks)`` timeline held at `at`; none before its start."""
    times, seen = timeline
    index = bisect.bisect_right(times, at) - 1
    return seen[index] if index >= 0 else ()


def marks_seen(timelines: dict) -> list:
    """``(start, end)`` on py-spy's clock of each stretch a thread's stack held `MARK`."""
    out = []
    for times, seen in timelines.values():
        began = None
        for at, stack in zip(times, seen):
            inside = any(frame[2].endswith(MARK) for frame in stack)
            if inside and began is None:
                began = at
            elif not inside and began is not None:
                out.append((began, at))
                began = None
    return sorted(out)


def offset(marks: list, seen: list, interval: float) -> float:
    """Seconds to add to py-spy's clock for the monotonic one. py-spy first sees a mark
    (`marks`, monotonic ``(start, end)``) within an `interval` of its start and stops
    within one of its end (`seen`; the first alone where a mark went unseen); the middle
    of what every mark allows."""
    if not marks or not seen:
        raise ValueError("py-spy saw no clock mark in the main thread")
    pairs = list(zip(marks, seen)) if len(marks) == len(seen) else [(marks[0], seen[0])]
    lows, highs = [], []
    for (start, end), (first, after) in pairs:
        lows += [start - first, end - after]
        highs += [start - first + interval, end - after + interval]
    low, high = max(lows), min(highs)
    if low <= high:
        return (low + high) / 2
    return float(np.mean([(lo + hi) / 2 for lo, hi in zip(lows, highs)]))


#: What `Tally` counts per test.
TALLIED = (
    "samples", "threads", "python_cpu", "running", "queued", "parked", "gil_waiting",
    "serialized",
)  # fmt: skip


class Tally:
    """The ``/proc`` samples classed per test as `pysayme.gil.Heartbeat._sample` classes
    its own, the stacks py-spy saw (`shift` seconds behind the monotonic clock) deciding
    a standard-library wait and the line a wait is charged to."""

    def __init__(self, spans: list, timelines: dict, shift: float, switch: float):
        self.spans = sorted(spans, key=lambda r: r["start"])
        self.starts = [r["start"] for r in self.spans]
        self.timelines, self.shift = timelines, shift
        self.least = gil.RAN * switch
        self.names = naming.Names()
        self.held = {r["test"]: dict.fromkeys(TALLIED, 0) for r in self.spans}
        self.waits: dict = {}

    def test_over(self, start: float, end: float):
        """The span of the test that ran over all of ``[start, end]``; None for none."""
        index = bisect.bisect_right(self.starts, start) - 1
        if index < 0:
            return None
        span = self.spans[index]
        return span if end <= span["end"] else None

    def stack(self, tid: int, at: float) -> tuple:
        timeline = self.timelines.get(tid)
        return stack_at(timeline, at - self.shift) if timeline else ()

    def add(self, span: float, at: float, test: str, seen: list) -> None:
        """Class `seen` (``(tid, used, queued, call)``, seconds over the `span` seconds to
        monotonic time `at`) into `test`'s counts."""
        held = self.held[test]
        held["samples"] += 1
        held["threads"] = max(held["threads"], len(seen))
        ran = {tid for tid, used, _, _ in seen if used >= self.least}
        waiting = []
        for tid, used, queued, call in seen:
            held["python_cpu"] += used
            used = min(used, span)
            queued = min(queued, span - used)
            held["running"] += used
            held["queued"] += queued
            rest = span - used - queued
            stack = self.stack(tid, at)
            if gil.parked_in(stack[0][0] if stack else "", None if call < 0 else call):
                held["parked"] += rest
            elif ran - {tid}:
                held["gil_waiting"] += rest
                if rest >= self.least:
                    waiting.append((tid, stack, rest))
        wanting = ran | {tid for tid, _, _ in waiting}
        if (
            len(wanting) > 1
            and sum(min(one[1], span) for one in seen) <= gil.ONE * span
        ):
            held["serialized"] += span
        sites = self.waits.setdefault(test, {})
        for _, stack, rest in waiting:
            if stack:
                frames = [(name, line) for name, line, _ in stack]
                gil.wait(self.names, sites, frames, rest, test)

    def run(self, states: np.ndarray, python: set) -> None:
        """Class every interval between two `states` samples that lies within one test,
        over the threads py-spy saw run Python (`python`, native ids)."""
        states = states[np.isin(states["tid"], np.array(sorted(python), dtype="i8"))]
        if states.size == 0:
            return
        groups = np.split(states, np.flatnonzero(np.diff(states["t"])) + 1)
        before: dict = {}
        last = None
        for group in tqdm(groups, desc="pysayme: parse", unit="sample", disable=None):
            at = float(group["t"][0])
            now = {
                int(r["tid"]): (int(r["run"]), int(r["wait"]), int(r["call"]))
                for r in group
            }
            span = self.test_over(last, at) if last is not None else None
            if span is not None:
                seen = []
                for tid, (cpu, queued, call) in now.items():
                    was = before.get(tid, (cpu, queued, call))
                    seen.append(
                        (
                            tid,
                            max(cpu - was[0], 0) / 1e9,
                            max(queued - was[1], 0) / 1e9,
                            call,
                        )
                    )
                self.add(at - last, at, span["test"], seen)
            before, last = now, at


def records(run: str) -> list[dict]:
    """The facts of run directory `run`: a ``run`` header, a ``gil`` record per test
    and its ``gil_wait_site`` records."""
    spans = spans_of(run)
    session = next(r for r in spans if r["kind"] == "session")
    tests = [r for r in spans if r["kind"] == "test"]
    marks = [(r["start"], r["end"]) for r in spans if r["kind"] == "mark"]
    sample = gil.settings()[2]
    with open(os.path.join(run, TRACE), encoding="utf-8") as f:
        timelines = stacks(json.load(f))
    shift = offset(marks, marks_seen(timelines), 1 / rate(sample))
    tally = Tally(tests, timelines, shift, session["switch_interval"])
    tally.run(np.load(os.path.join(run, STATES)), set(timelines))
    out = []
    for span in tests:
        wall = span["end"] - span["start"]
        record = {
            "kind": "gil", "test": span["test"], "wall": wall, "cpu": span["cpu"],
            "parallelism": span["cpu"] / wall if wall > 0 else 0.0,
            "switch_interval": session["switch_interval"],
            "gil_enabled": span["gil_enabled"],
            "free_threaded": session["free_threaded"], "failed": span["failed"],
        }  # fmt: skip
        counts = tally.held[span["test"]]
        for k in (*gil.METRICS, *gil.COUNTS):
            measured = span["gil_enabled"] and k not in HEARTBEAT_ONLY
            record[k] = counts[k] if measured else gil.ABSENT
        out.append(record)
        if span["gil_enabled"]:
            out.extend(tally.waits.get(span["test"], {}).values())
    state = "sampled" if session["gil_enabled"] else gil.ABSENT
    head = churn.run_header(
        gil.BACKEND, 0, {},
        churn.exactness({"gil_waiting": state, "serialized": state}), gil.METRICS,
        sampler=SAMPLER, rate=rate(sample), sample=sample, clock_offset=shift,
        switch_interval=session["switch_interval"], gil_enabled=session["gil_enabled"],
        free_threaded=session["free_threaded"], python=session["python"],
    )  # fmt: skip
    return [head, *out]


def main(argv=None) -> int:
    """``python -m pysayme.pyspy RUN FACTS``: append the facts of run directory RUN to
    FACTS; exit 2, said on stderr, where RUN cannot be parsed."""
    run, facts = argv if argv is not None else sys.argv[1:]
    try:
        lines = records(run)
    except (OSError, ValueError, StopIteration, KeyError) as error:
        print(f"pysayme: cannot parse the py-spy run: {error!r}", file=sys.stderr)
        return 2
    churn.append(facts, lines)
    return 0


if __name__ == "__main__":
    sys.exit(main())
