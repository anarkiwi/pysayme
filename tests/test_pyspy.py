"""The gil backend's py-spy sampler: thread states read from outside the test process."""

import json
import os
import sys
import threading
import time

import numpy as np
import pytest

from conftest import collect, unstarved, until
from pysayme import churn, gil, pyspy
from pysayme.cli import main

SPY = pyspy.executable()
#: Why py-spy cannot trace here, as ``churn collect --sampler py-spy`` finds it.
CANNOT = (
    "py-spy is not installed" if SPY is None else pyspy.problem(SPY, sys.executable)
)
traces = pytest.mark.skipif(bool(CANNOT), reason=CANNOT)
HERE = os.path.abspath(__file__)
THREADING = next(p for p in gil.PARKED if p.endswith(os.sep + "threading.py"))
FUTEX = gil.FUTEX or 202
#: The line the synthetic threads spin on, and the monotonic time py-spy's clock starts at.
LINE, ZERO = 7, 1000.0


@pytest.mark.parametrize(
    "args, wanted",
    [
        ((), False), (("-n", "4"), True), (("-n0",), False), (("-n", "0"), False),
        (("--numprocesses=auto",), True), (("--numprocesses", "2"), True),
        (("-nauto",), True), (("-q", "tests"), False), (("-n",), True),
    ],
)  # fmt: skip
def test_xdist_arguments_are_found(args, wanted):
    assert pyspy.xdist(args) is wanted


def test_the_rate_follows_the_sample_interval():
    assert pyspy.rate(0.01) == 100 and pyspy.rate(0.004) == 250 and pyspy.rate(5) == 1


def _events(tid, native, name, timeline):
    """py-spy's chrometrace events for one thread: `timeline` is ``(ts, stack)`` with
    stacks ``(filename, line, name)`` outermost first; an empty stack ends the thread.
    """
    out, held = [], []
    for ts, stack in timeline:
        frames = [("", 0, f"thread ({native}): {name}"), *stack] if stack else []
        keep = 0
        while keep < min(len(held), len(frames)) and held[keep] == frames[keep]:
            keep += 1
        for frame in reversed(held[keep:]):
            out.append(_event(tid, frame, "E", ts))
        for frame in frames[keep:]:
            out.append(_event(tid, frame, "B", ts))
        held = frames
    return out


def _event(tid, frame, phase, ts):
    return {
        "args": {"filename": frame[0], "line": frame[1]}, "cat": "py-spy",
        "name": frame[2], "ph": phase, "pid": 1, "tid": tid, "ts": ts,
    }  # fmt: skip


def _run_dir(tmp_path, enabled=True):
    """A run directory as `pyspy.collect` leaves it: the main thread marks the clock for
    0.1 s, then joins two threads that spin on `LINE` for 1 s, each running half of every
    sample and waiting on a futex for the rest, beside a native thread py-spy never saw.
    """
    main_frames = [(HERE, 1, "test_spin")]
    mark = [*main_frames, (pyspy.__file__, 1, pyspy.MARK)]
    join = [*main_frames, (THREADING, 1, "Thread.join")]
    spin = [(HERE, LINE, "spin")]
    events = _events(1, 100, "MainThread", [
        (0, mark), (100_000, join), (1_100_000, mark), (1_200_000, main_frames),
    ])  # fmt: skip
    for tid, native in ((2, 200), (3, 300)):
        events += _events(tid, native, "spin", [(100_000, spin), (1_100_000, ())])
    events.sort(key=lambda e: e["ts"])
    (tmp_path / pyspy.TRACE).write_text(json.dumps(events))
    rows = []
    for k in range(101):
        at = ZERO + 0.1 + k * 0.01
        rows.append((at, 100, 0, 0, FUTEX))
        for native in (200, 300):
            rows.append((at, native, k * 5_000_000, 0, FUTEX))
        rows.append((at, 400, k * 10_000_000, 0, pyspy.RUNNING))
    np.save(tmp_path / pyspy.STATES, np.array(rows, dtype=pyspy.STATE))
    spans = [
        {"kind": "session", "pid": 1, "switch_interval": 0.005, "gil_enabled": enabled,
         "free_threaded": False, "python": {"version": "3", "executable": "python"}},
        {"kind": "mark", "start": ZERO, "end": ZERO + 0.1},
        {"kind": "test", "test": "t::spin", "start": ZERO + 0.1, "end": ZERO + 1.1,
         "cpu": 1.0, "gil_enabled": enabled, "failed": False},
        {"kind": "mark", "start": ZERO + 1.1, "end": ZERO + 1.2},
        {"kind": "end", "exitstatus": 0},
    ]  # fmt: skip
    (tmp_path / pyspy.SPANS).write_text("".join(json.dumps(r) + "\n" for r in spans))
    return tmp_path


def test_stacks_follow_each_thread_by_its_native_id(tmp_path):
    events = json.loads((_run_dir(tmp_path) / pyspy.TRACE).read_text())
    timelines = pyspy.stacks(events)
    assert set(timelines) == {100, 200, 300}
    assert pyspy.stack_at(timelines[200], 0.5)[0][:2] == (HERE, LINE)
    assert pyspy.stack_at(timelines[200], 0.05) == ()
    assert pyspy.stack_at(timelines[200], 1.15) == ()
    assert pyspy.stack_at(timelines[100], 0.5)[0][0] == THREADING
    assert pyspy.marks_seen(timelines) == [(0.0, 0.1), (1.1, 1.2)]


def test_the_offset_is_what_every_mark_allows():
    marks = [(ZERO, ZERO + 0.1), (ZERO + 1.1, ZERO + 1.2)]
    seen = [(0.004, 0.106), (1.105, 1.207)]
    got = pyspy.offset(marks, seen, 0.01)
    assert ZERO - 0.004 <= got <= ZERO + 0.01 - 0.007
    assert pyspy.offset(marks[:1], seen, 0.01) == pytest.approx(ZERO)
    assert pyspy.offset(marks, [(0.0, 0.1), (1.0, 1.1)], 0.01) == pytest.approx(
        ZERO + 0.055
    )
    with pytest.raises(ValueError, match="no clock mark"):
        pyspy.offset(marks, [], 0.01)


def test_two_spinning_threads_wait_for_the_gil_at_their_line(tmp_path):
    lines = pyspy.records(str(_run_dir(tmp_path)))
    head, record, *waits = lines
    assert head["sampler"] == "py-spy" and head["rate"] == 100
    assert head["exactness"]["gil_waiting"] == "sampled"
    assert head["exactness"]["stalled"] == "absent"
    assert head["clock_offset"] == pytest.approx(ZERO, abs=0.01)
    assert record["test"] == "t::spin" and record["samples"] == 100
    assert record["threads"] == 3  # the native thread is no Python thread
    assert record["gil_waiting"] == pytest.approx(1.0)
    assert record["running"] == pytest.approx(1.0)
    assert record["serialized"] == pytest.approx(1.0)
    assert record["parked"] == pytest.approx(1.0)  # the main thread, in join
    assert record["queued"] == 0 and record["parallelism"] == pytest.approx(1.0)
    for k in pyspy.HEARTBEAT_ONLY:
        assert record[k] == "absent"
    (wait,) = waits
    assert wait["kind"] == "gil_wait_site" and wait["test"] == "t::spin"
    assert wait["line"].startswith(f"tests/test_pyspy.py:{LINE}#")
    assert wait["samples"] == 200 and wait["waited"] == pytest.approx(1.0)


def test_without_a_gil_every_count_is_absent(tmp_path):
    lines = pyspy.records(str(_run_dir(tmp_path, enabled=False)))
    head, record = lines[0], lines[1]
    assert head["exactness"]["gil_waiting"] == "absent" and not head["gil_enabled"]
    assert all(record[k] == "absent" for k in (*gil.METRICS, *gil.COUNTS))


def test_main_appends_the_facts_or_says_why_not(tmp_path, capsys):
    out = tmp_path / "f.jsonl"
    assert pyspy.main([str(_run_dir(tmp_path)), str(out)]) == 0
    facts = churn.load(out)
    assert facts.samplers() == {"py-spy"}
    assert facts.gils["t::spin"]["gil_waiting"] == pytest.approx(1.0)
    assert pyspy.main([str(tmp_path / "none"), str(out)]) == 2
    assert "cannot parse the py-spy run" in capsys.readouterr().err


def test_a_sample_that_runs_alone_or_sleeps_waits_for_nothing():
    tally = pyspy.Tally([{"test": "t", "start": 0.0, "end": 1.0}], {}, 0.0, 0.005)
    tally.add(0.01, 0.5, "t", [(1, 0.01, 0.0, pyspy.RUNNING), (2, 0.0, 0.0, 230)])
    tally.add(0.01, 0.6, "t", [(1, 0.004, 0.006, pyspy.RUNNING), (2, 0.01, 0, -1)])
    held = tally.held["t"]
    assert held["gil_waiting"] == 0 and held["serialized"] == 0
    assert held["parked"] == pytest.approx(0.01) and held["queued"] == pytest.approx(
        0.006
    )
    assert tally.test_over(-1.0, 0.5) is None and tally.test_over(0.5, 2.0) is None


def test_proc_samples_read_this_process():
    gate = threading.Event()
    other = threading.Thread(target=gate.wait)
    other.start()
    try:
        rows = np.array(pyspy.proc_sample(os.getpid(), 1.0), dtype=pyspy.STATE)
    finally:
        gate.set()
        other.join()
    assert len(rows) >= 2 and set(rows["t"]) == {1.0}
    assert other.native_id in set(rows["tid"]) and (rows["run"] > 0).any()
    assert not pyspy.proc_sample(-1, 0.0)


def test_states_read_the_pid_the_plugin_wrote(tmp_path):
    states = pyspy.States(str(tmp_path), 0.005)
    states.start()
    time.sleep(0.02)
    (tmp_path / pyspy.SPANS).write_text(
        json.dumps({"kind": "session", "pid": os.getpid()}) + "\n"
    )
    assert until(lambda: len(states.rows) > 0, 10.0)
    rows = states.stop()
    assert rows.dtype == pyspy.STATE and len(rows) > 0
    assert threading.get_native_id() in set(rows["tid"])


def test_the_plugin_writes_spans_marks_and_the_exit_status(tmp_path):
    plugin = pyspy.Plugin(str(tmp_path), 0.001)
    plugin.session()

    class Item:  # pylint: disable=too-few-public-methods
        """A test, as the hooks see it."""

        nodeid = "t::x"

    class Report:  # pylint: disable=too-few-public-methods
        """A failed phase's report."""

        failed = True

    hook = plugin.pytest_runtest_protocol(Item(), None)
    next(hook)
    plugin.pytest_runtest_logreport(Report())
    with pytest.raises(StopIteration):
        next(hook)
    plugin.pytest_sessionfinish(None, 1)
    spans = pyspy.spans_of(str(tmp_path))
    assert [r["kind"] for r in spans] == ["session", "mark", "test", "mark", "end"]
    assert spans[0]["pid"] == os.getpid() and spans[2]["failed"]
    assert spans[1]["end"] - spans[1]["start"] >= pyspy.MARK_MIN
    assert spans[-1]["exitstatus"] == 1


def test_the_plugin_refuses_xdist_workers(monkeypatch, tmp_path):
    class Config:  # pylint: disable=too-few-public-methods
        """A pytest config asking for xdist workers."""

        class option:  # pylint: disable=invalid-name,too-few-public-methods
            """Its options."""

            numprocesses = 4

    assert pyspy.pytest_configure(Config()) is None  # no run directory: not loaded
    monkeypatch.setenv(pyspy.ENV, str(tmp_path))
    with pytest.raises(pytest.UsageError, match="-n 0"):
        pyspy.pytest_configure(Config())


def _script(path, text):
    path.write_text("#!/bin/sh\n" + text)
    path.chmod(0o755)
    return str(path)


def test_the_probe_names_the_cause_and_the_fix(monkeypatch, tmp_path):
    monkeypatch.setattr(pyspy, "_scope", lambda: 3)
    assert "ptrace_scope = 3" in pyspy.problem("py-spy", sys.executable)
    monkeypatch.setattr(pyspy, "_scope", lambda: 2)
    monkeypatch.setattr(pyspy, "_capable", lambda: False)
    said = pyspy.problem("py-spy", sys.executable)
    assert "ptrace_scope = 2" in said and "CAP_SYS_PTRACE" in said
    monkeypatch.setattr(pyspy, "_scope", lambda: 1)
    denied = _script(
        tmp_path / "denied",
        "echo 'Error: Permission denied (os error 13)' >&2\nexit 1\n",
    )
    said = pyspy.problem(denied, sys.executable)
    assert "Permission denied (os error 13)" in said and "seccomp" in said
    assert "could not run" in pyspy.problem(str(tmp_path / "none"), sys.executable)


def test_capability_and_scope_are_read_from_proc():
    assert pyspy._capable() in (True, False)  # pylint: disable=protected-access
    assert pyspy._scope() in (None, 0, 1, 2, 3)  # pylint: disable=protected-access


def test_py_spy_is_found_beside_the_interpreter(monkeypatch, tmp_path):
    spy = _script(tmp_path / "py-spy", "exit 0\n")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    assert pyspy.executable() == spy
    monkeypatch.setattr(sys, "executable", str(tmp_path / "bin" / "python"))
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    assert pyspy.executable() is None


# -- the command line --------------------------------------------------------------------------


def _collect(tmp_path, *more):
    return main(
        ["churn", "collect", "--facts", str(tmp_path / "f.jsonl"), "--backend", "gil",
         "--sampler", "py-spy", *more]
    )  # fmt: skip


def test_the_sampler_is_checked_before_any_test_runs(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as exited:
        main(["churn", "collect", "--facts", "f", "--sampler", "perf"])
    assert exited.value.code == 2
    assert (
        main(
            ["churn", "collect", "--facts", str(tmp_path / "f"), "--sampler", "py-spy"]
        )
        == 2
    )
    assert "--sampler runs the gil backend only" in capsys.readouterr().err
    monkeypatch.setattr(pyspy, "executable", lambda: None)
    assert _collect(tmp_path) == 2
    assert "pip install 'pysayme[gil]'" in capsys.readouterr().err
    monkeypatch.setattr(pyspy, "executable", lambda: "py-spy")
    assert _collect(tmp_path, "--", "-n", "2") == 2
    assert "-n 0" in capsys.readouterr().err
    monkeypatch.setattr(pyspy, "problem", lambda *_: "ptrace is disabled on this host")
    assert _collect(tmp_path) == 2
    assert "pysayme: ptrace is disabled on this host" in capsys.readouterr().err
    assert not (tmp_path / "f.jsonl").exists()


def _two_samplers(tmp_path):
    spied = tmp_path / "spy.jsonl"
    assert pyspy.main([str(_run_dir(tmp_path)), str(spied)]) == 0
    beat = tmp_path / "beat.jsonl"
    churn.append(beat, gil.Heartbeat(0.02, 0.001).lines("test"))
    return str(beat), str(spied)


def test_diff_and_gate_refuse_two_samplers(tmp_path, capsys):
    beat, spied = _two_samplers(tmp_path)
    assert main(["churn", "diff", beat, spied]) == 2
    said = capsys.readouterr().err
    assert "from the heartbeat sampler" in said and "from the py-spy sampler" in said
    assert main(["churn", "gate", spied, beat]) == 2
    assert main(["churn", "gate", spied, spied]) == 0


def test_the_report_names_the_sampler(tmp_path, capsys):
    beat, spied = _two_samplers(tmp_path)
    assert main(["churn", "report", spied]) == 0
    text = capsys.readouterr().out
    assert "samplers: py-spy (py-spy and /proc, outside the test process)" in text
    assert "waited longest on a held GIL" not in text
    assert "tests/test_pyspy.py:7#" in text and "t::spin: 1000 ms waiting" in text
    assert main(["churn", "report", spied, beat]) == 0
    text = capsys.readouterr().out
    assert (
        "heartbeat (a thread in the test process; its waits are a lower bound)" in text
    )


# -- live: py-spy reading real threads ---------------------------------------------------------

PROJECT = """\
import hashlib
import threading
import time


def busy(seconds):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def hashing(seconds, buffer=b"x" * (16 << 20)):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        hashlib.sha256(buffer).digest()


def threads(work, seconds, count=2):
    started = [threading.Thread(target=work, args=(seconds,)) for _ in range(count)]
    for one in started:
        one.start()
    for one in started:
        one.join()
"""
TESTS = """\
import time

from proj import busy, hashing, threads


def test_busy():
    threads(busy, 1.0)


def test_hashing():
    threads(hashing, 1.0)


def test_sleep():
    threads(time.sleep, 0.5)
"""
BUSY = "tests/test_proj.py::test_busy"


@pytest.fixture(name="project")
def _project(tmp_path):
    (tmp_path / "pyspy").mkdir()
    (tmp_path / "pyspy" / "pyproject.toml").write_text("[tool.pysayme]\n")
    (tmp_path / "pyspy" / "proj.py").write_text(PROJECT)
    (tmp_path / "pyspy" / "tests").mkdir()
    (tmp_path / "pyspy" / "tests" / "test_proj.py").write_text(TESTS)
    return tmp_path / "pyspy"


@traces
def test_live_threads_wait_hash_and_sleep(project):
    def run():
        return collect(
            project,
            project / "f.jsonl",
            "--backend",
            "gil",
            "--sampler",
            "py-spy",
            passed=True,
        )

    facts = unstarved(
        run,
        lambda got: all(
            one["running"] + one["gil_waiting"] >= 0.75 * one["wall"]
            for test, one in got.gils.items()
            if test != "tests/test_proj.py::test_sleep"
        ),
    )
    head = facts.headers[0]
    assert head["sampler"] == "py-spy" and head["rate"] == 100
    busy = facts.gils[BUSY]
    wall = busy["wall"]
    assert busy["gil_waiting"] + busy["queued"] >= 0.7 * wall  # wall x (2 threads - 1)
    assert busy["gil_waiting"] <= 1.1 * wall and busy["serialized"] >= 0.6 * wall
    assert busy["samples"] >= 0.5 * wall / 0.01 and busy["stalls"] == "absent"
    top = max(facts.gil_wait_lines(), key=lambda r: r["waited"])
    assert top["line"].startswith(("proj.py:8#", "proj.py:9#")) and top["project"]
    assert BUSY in top["tests"]
    hashed = facts.gils["tests/test_proj.py::test_hashing"]
    assert hashed["gil_waiting"] <= 0.35 * hashed["wall"]
    assert hashed["running"] + hashed["queued"] >= 0.8 * hashed["wall"]
    slept = facts.gils["tests/test_proj.py::test_sleep"]
    assert slept["parked"] >= 0.8 * 3 * 0.5 and slept["gil_waiting"] <= 0.05


@traces
def test_py_spy_samples_busy_threads_fully_beside_the_heartbeat(
    project, monkeypatch, capsys
):
    monkeypatch.chdir(project)
    ahead = os.environ.get("PYTHONPATH")
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join(filter(None, [str(project), ahead]))
    )
    test = ["--", "-q", "-p", "no:cacheprovider", "-p", "no:pysayme", "-o", "addopts="]

    def both():
        got = {}
        for sampler in pyspy.SAMPLERS:
            out = project / f"{sampler}.jsonl"
            args = ["churn", "collect", "--backend", "gil", "--sampler", sampler]
            assert main([*args, "--facts", str(out), *test, BUSY]) == 0
            got[sampler] = churn.load(out).gils[BUSY]
        return got

    got = unstarved(
        both, lambda got: all(one["cpu"] >= 0.75 * one["wall"] for one in got.values())
    )
    said = capsys.readouterr().err
    assert "pysayme: record: done in" in said and "pysayme: parse: done in" in said
    beat, spied = got["heartbeat"], got["py-spy"]
    waited = spied["gil_waiting"] + spied["queued"]
    assert 0.7 * spied["wall"] <= waited <= 1.3 * spied["wall"], (beat, spied)
    assert spied["samples"] >= beat["samples"] * 0.8
