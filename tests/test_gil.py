"""The gil backend of the facts: calls that held the GIL, charged to their lines."""

import ctypes
import ctypes.util
import hashlib
import inspect
import os
import sys
import threading
import time
import warnings

import pytest

from conftest import collect, plugin_once, unstarved, until
from pysayme import churn, cli, gil, policy
from pysayme.cli import main

LIBC = ctypes.PyDLL(ctypes.util.find_library("c"))
HOLD = 0.2
#: Samples a thread measurement takes before its threads stop.
SAMPLES = 10


def hold(seconds):
    """Block in C for `seconds`, the GIL held throughout (``PyDLL`` keeps it)."""
    LIBC.usleep(int(seconds * 1e6))


def busy(seconds):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def hashing(seconds, buffer=b"x" * (16 << 20)):
    """Hash `buffer` over and over for `seconds`: ``hashlib`` releases the GIL."""
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        hashlib.sha256(buffer).digest()


def _beat(work, stall=0.02):
    beat = gil.Heartbeat(stall, 0.001)
    beat.begin("t")
    try:
        work()
    finally:
        record = beat.end()
    return record, [r for r in beat.records[1:] if r["kind"] == "gil_site"]


def _threads(work, seconds, count=2):
    """`_measure` of `count` threads running `work`, from a run in which the host gave
    them a CPU at least three quarters of the time."""
    return unstarved(
        lambda: _measure(work, seconds, count),
        lambda got: got[0]["queued"] <= 0.25 * count * got[0]["wall"],
    )


def _measure(work, seconds, count):
    """The ``gil`` record and ``gil_wait_site`` records of `count` threads running
    `work` for `seconds`, then on until the heartbeat has taken `SAMPLES` samples (it
    needs the GIL to, and busy threads can keep it from it), while the main thread joins
    them."""
    end = time.monotonic() + 60

    def repeat():
        work(seconds)
        while beat.held["samples"] < SAMPLES and time.monotonic() < end:
            work(0.05)

    def run():
        threads = [threading.Thread(target=repeat) for _ in range(count)]
        for one in threads:
            one.start()
        for one in threads:
            one.join()

    beat = gil.Heartbeat(0.02, 0.001)
    beat.begin("t")
    try:
        run()
    finally:
        record = beat.end()
    return record, [r for r in beat.records if r["kind"] == "gil_wait_site"]


def test_a_call_that_holds_the_gil_stalls_at_its_line():
    line = inspect.getsourcelines(hold)[1] + 2
    record, sites = _beat(lambda: hold(HOLD))
    assert record["stalls"] >= 1 and record["max_stall"] >= HOLD * 0.75
    assert record["stalled"] >= record["max_stall"] and record["ticks"] > 0
    assert record["gil_enabled"] and record["switch_interval"] == pytest.approx(0.005)
    site = max(sites, key=lambda s: s["stalled"])
    assert site["line"].startswith(f"tests/test_gil.py:{line}#")
    assert site["source"] == "LIBC.usleep(int(seconds * 1e6))"
    assert not site["project"] and site["count"] >= 1 and site["test"] == "t"


def test_a_wake_the_host_delayed_is_no_stall(monkeypatch):
    real = gil.schedstat

    def queued_throughout(native_id):
        """The heartbeat's own wait for a CPU as all the time since it began."""
        if native_id == threading.get_native_id():
            return 0.0, time.perf_counter()
        return real(native_id)

    monkeypatch.setattr(gil, "schedstat", queued_throughout)
    record, sites = _beat(lambda: hold(HOLD))
    assert record["stalls"] == 0 and not sites and record["ticks"] > 0


def test_a_compute_hold_beside_a_parked_thread_is_charged_to_the_holder_alone():
    gate = threading.Event()
    other = threading.Thread(target=gate.wait)
    other.start()

    def held_then_busy():
        """The hold, then Python on a line of this file until the heartbeat has woken, so
        the holder is not yet in `Heartbeat.end`'s wait when its stall is charged."""
        hold(HOLD)
        busy(0.05)

    try:
        record, sites = _beat(held_then_busy)
    finally:
        gate.set()
        other.join()
    assert record["stalls"] >= 1 and record["threads"] >= 2
    assert {s["line"].split(":")[0] for s in sites} == {"tests/test_gil.py"}


def test_busy_python_threads_contend_and_hold_little():
    def work():
        threads = [threading.Thread(target=busy, args=(0.3,)) for _ in range(2)]
        for one in threads:
            one.start()
        for one in threads:
            one.join()

    record, sites = unstarved(
        lambda: _beat(work), lambda got: got[0]["cpu"] >= 0.75 * got[0]["wall"]
    )
    assert record["stalled"] <= 0.2 * record["wall"], (record, sites)
    assert record["threads"] >= 2


def test_busy_python_threads_queue_behind_the_gil_at_their_line():
    line = inspect.getsourcelines(busy)[1] + 2
    record, waits = _threads(busy, 0.4)
    assert record["samples"] > 0 and record["gil_waiting"] >= 0.05
    assert record["serialized"] >= 0.1 * record["wall"]
    assert record["parallelism"] < 1.5 and record["cpu"] >= record["python_cpu"] * 0.5
    assert record["parked"] >= 0.1  # the main thread, in join
    top = max(waits, key=lambda w: w["waited"])
    assert top["line"].startswith(f"tests/test_gil.py:{line}#")
    assert top["waited"] >= 0.5 * sum(w["waited"] for w in waits)
    assert top["source"] == "while time.perf_counter() < end:" and top["samples"] >= 1


def test_threads_in_calls_that_release_the_gil_do_not_wait_for_it():
    record, _ = _threads(hashing, 0.4)
    assert record["running"] + record["queued"] >= 0.2
    assert record["gil_waiting"] <= 0.25 * (record["running"] + record["queued"])
    busy_record, _ = _threads(busy, 0.4)
    assert record["gil_waiting"] < busy_record["gil_waiting"]


def test_sleeping_threads_are_parked_not_waiting():
    record, waits = _threads(time.sleep, 0.3)
    assert record["parked"] >= 0.5 * 3 * 0.3
    assert record["gil_waiting"] < 0.02 and not waits and record["serialized"] == 0


def test_a_thread_s_state_comes_from_proc():
    cpu, queued, call = gil.task_state(threading.get_native_id())
    assert cpu > 0 and queued >= 0 and call is not None  # this thread is in a read
    assert gil.task_state(-1) == (None, None, None)
    gate = threading.Event()
    other = threading.Thread(target=gate.wait)
    other.start()
    try:
        assert until(lambda: gil.task_state(other.native_id)[2] == gil.FUTEX)
    finally:
        gate.set()
        other.join()


def test_a_thread_is_parked_in_a_standard_library_wait_or_another_syscall():
    frame = inspect.currentframe()
    assert not gil.parked(frame, None) and not gil.parked(frame, gil.FUTEX)
    assert gil.parked(frame, 230 if gil.FUTEX != 230 else 231)
    waiting = []
    gate = threading.Event()
    other = threading.Thread(
        target=lambda: waiting.append(gate.wait(1)) or None
    )  # fmt: skip
    other.start()
    try:
        assert until(lambda: gil.task_state(other.native_id)[2] == gil.FUTEX)
        frames = sys._current_frames()  # pylint: disable=protected-access
        assert gil.parked(frames[other.ident], gil.FUTEX)
    finally:
        gate.set()
        other.join()


def test_a_sleep_releases_the_gil_and_stalls_nothing():
    record, sites = _beat(lambda: time.sleep(HOLD), stall=0.1)
    assert record["stalls"] == 0 and not sites
    assert record["ticks"] > 10


def test_a_fork_stops_the_heartbeat_first_and_starts_it_after():
    beat = gil.Heartbeat(0.02, 0.001)
    beat.begin("t")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            pid = os.fork()
            if not pid:
                os._exit(0)  # pylint: disable=protected-access
        os.waitpid(pid, 0)
        assert beat.thread is not None and beat.thread.is_alive()
    finally:
        beat.end()
    assert beat.thread is None


def test_without_a_gil_the_stalls_are_absent(monkeypatch):
    monkeypatch.setattr(gil, "gil_enabled", lambda: False)
    beat = gil.Heartbeat(0.02, 0.001)
    beat.begin("t")
    record = beat.end()
    assert beat.thread is None
    assert record["stalls"] == record["stalled"] == record["ticks"] == "absent"
    head = beat.lines("test")[0]
    assert head["exactness"]["stalled"] == "absent" and not head["gil_enabled"]


def test_settings_come_from_the_environment(monkeypatch):
    assert gil.settings() == (
        gil.STALL_MS / 1e3, gil.TICK_MS / 1e3, gil.SAMPLE_MS / 1e3
    )  # fmt: skip
    monkeypatch.setenv(gil.STALL_ENV, "50")
    monkeypatch.setenv(gil.TICK_ENV, "2")
    monkeypatch.setenv(gil.SAMPLE_ENV, "5")
    assert gil.settings() == (0.05, 0.002, 0.005)


def test_collect_passes_the_sample_interval_on(tmp_path):
    args = cli.parser().parse_args(
        ["churn", "collect", "--backend", "gil", "--sample-ms", "5", "--facts", "f"]
    )
    env, _ = cli._backend(args, str(tmp_path / "f"))  # pylint: disable=protected-access
    assert env[gil.SAMPLE_ENV] == "5.0" and gil.STALL_ENV not in env


def test_a_worker_s_heartbeat_names_its_parent():
    worker = gil.child({"stall": 0.02, "tick": 0.001, "test": "t"}, None)
    hold(0.05)
    worker.stop()
    lines = worker()
    assert lines[0]["kind"] == "run" and lines[0]["backend"] == "gil"
    record = lines[1]
    assert record["parent"] == os.getppid() and record["pid"] == os.getpid()


def test_the_plugin_writes_once_per_worker(tmp_path):
    out = tmp_path / "f.jsonl"
    facts = plugin_once(gil.Plugin(str(out)), out)
    assert set(facts.gils) == {"t::x"}


def _gil(test, stalls, stalled, **more):
    return {
        "kind": "gil", "test": test, "wall": 1.0, "ticks": 900, "threads": 2,
        "stalls": stalls, "stalled": stalled, "max_stall": stalled, "contended": 0,
        "contended_stalled": 0.0, "switch_interval": 0.005, "gil_enabled": True,
        "free_threaded": False, **more,
    }  # fmt: skip


def _site(line, test, count, stalled, project=True):
    return {
        "kind": "gil_site", "line": line, "source": "f(x)", "project": project,
        "test": test, "count": count, "stalled": stalled, "max_stall": stalled,
    }  # fmt: skip


def _wait(line, test, samples, waited, project=True):
    return {
        "kind": "gil_wait_site", "line": line, "source": "x += 1", "project": project,
        "test": test, "samples": samples, "waited": waited,
    }  # fmt: skip


def _facts(path, rows):
    churn.append(path, gil.Heartbeat(0.02, 0.001).lines("test") + rows)
    return churn.load(path)


def test_a_test_run_twice_keeps_the_larger_and_workers_are_kept_apart(tmp_path):
    facts = _facts(
        tmp_path / "f.jsonl",
        [
            _gil("a", 1, 0.05), _gil("a", 3, 0.2), _gil("a", 1, 0.03, parent=1, pid=2),
            _gil("b", "absent", "absent"), _site("p.py:3#x", "a", 1, 0.05),
            _site("p.py:3#x", "a", 2, 0.04), _site("p.py:3#x", "b", 1, 0.5),
            _site("dep.py:9#y", "a", 1, 0.03, project=False),
        ],
    )  # fmt: skip
    assert facts.gils["a"]["stalls"] == 3 and facts.gils["a"]["stalled"] == 0.2
    assert len(facts.gil_workers) == 1 and facts.gils["b"]["stalls"] == "absent"
    line = next(r for r in facts.gil_lines() if r["line"] == "p.py:3#x")
    assert (line["count"], line["stalled"], line["tests"]) == (
        3,
        0.55,
        {"a": 0.05, "b": 0.5},
    )
    measured = churn.measures(facts)
    assert measured[("gil a", "stalls")] == 3
    assert measured[("gil_site p.py:3#x", "stalled")] == 0.55
    assert ("gil b", "stalls") not in measured
    assert [r["test"] for r in policy.gil_tests(facts)] == ["a"]
    rows = policy.gil_sites(facts, policy.Policy(gil_min_ms=40))
    assert [r["line"] for r in rows] == ["p.py:3#x"]


def test_diff_and_gate_judge_time_by_its_own_floor(tmp_path, capsys):
    before = _facts(
        tmp_path / "a.jsonl", [_gil("a", 1, 0.03), _site("p.py:3#x", "a", 1, 0.03)]
    )
    after = _facts(
        tmp_path / "b.jsonl", [_gil("a", 2, 0.5), _site("p.py:3#x", "a", 2, 0.5)]
    )
    rows = churn.diff(before, after)
    found = policy.regressions(rows)
    assert {(r["key"], r["metric"]) for r in found} == {
        ("gil a", "stalled"), ("gil a", "max_stall"), ("gil_site p.py:3#x", "stalled"),
        ("gil_site p.py:3#x", "max_stall"),
    }  # fmt: skip
    assert all(r["limit_floor"] == policy.GATE_MIN_SECONDS for r in found)
    assert not policy.regressions(rows, policy.Policy(gate_min_seconds=1.0))
    args = ["churn", "gate", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")]
    assert main(args) == 1
    out = capsys.readouterr().out
    assert (
        "  gil a stalled: 30 ms -> 500 ms (+470 ms, 16.67x; limits 1.1x and 100 ms)"
        in out
    )
    assert main([*args, "--min-seconds", "1"]) == 0


def test_the_report_names_tests_and_lines(tmp_path, capsys):
    path = tmp_path / "f.jsonl"
    _facts(
        path,
        [_gil("a", 2, 0.25, contended=3, contended_stalled=0.06),
         _site("p.py:3#x", "a", 2, 0.25)],
    )  # fmt: skip
    head = gil.Heartbeat(0.02, 0.001).lines("test")[0]
    churn.append(path, [{**head, "gil_enabled": False}])
    assert main(["churn", "report", str(path)]) == 0
    text = capsys.readouterr().out
    assert "1 of 2 processes ran without a GIL" in text
    assert "the 1 tests that waited longest on a held GIL (stalls over 20 ms" in text
    assert (
        "  a: 250 ms stalled in 2 stalls, longest 250 ms, of 1000 ms; up to 2 threads; "
        "60 ms more in 3 stalls threads contended for" in text
    )
    assert "  p.py:3#x: 250 ms in 2 stalls, longest 250 ms; most in a\n    f(x)" in text


def test_waits_merge_per_line_and_rank_by_thread_time(tmp_path):
    queued = {"cpu": 1.0, "python_cpu": 0.9, "samples": 90, "running": 0.9}
    queued.update(parked=1.0, gil_waiting=0.8, serialized=0.9, parallelism=1.0)
    facts = _facts(
        tmp_path / "f.jsonl",
        [
            _gil("a", 0, 0.0, **queued), _gil("a", 0, 0.0, **{**queued, "cpu": 1.5}),
            _gil("b", 0, 0.0, **{**queued, "gil_waiting": 0.01}), _gil("c", 0, 0.0),
            _wait("p.py:5#w", "a", 40, 0.5), _wait("p.py:5#w", "a", 30, 0.3),
            _wait("p.py:5#w", "b", 2, 0.01), _wait("q.py:1#v", "a", 9, 0.005),
        ],
    )  # fmt: skip
    assert facts.gils["a"]["cpu"] == 1.5 and facts.gils["a"]["parallelism"] == 1.5
    lines = {r["line"]: r for r in facts.gil_wait_lines()}
    assert (lines["p.py:5#w"]["samples"], lines["p.py:5#w"]["waited"]) == (42, 0.51)
    assert lines["p.py:5#w"]["tests"] == {"a": 0.5, "b": 0.01}
    measured = churn.measures(facts)
    assert measured[("gil a", "gil_waiting")] == 0.8
    assert measured[("gil a", "serialized")] == 0.9
    assert measured[("gil_wait_site p.py:5#w", "waited")] == 0.51
    assert measured[("gil_wait_site p.py:5#w", "samples")] == 42
    assert ("gil a", "parallelism") not in measured and (
        "gil c",
        "gil_waiting",
    ) not in (measured)
    assert [r["test"] for r in policy.gil_waiting(facts)] == ["a"]
    assert [r["line"] for r in policy.gil_wait_sites(facts)] == ["p.py:5#w"]
    rules = policy.Policy(gil_min_ms=1)
    assert [r["line"] for r in policy.gil_wait_sites(facts, rules)] == [
        "p.py:5#w", "q.py:1#v",
    ]  # fmt: skip
    assert policy.gate_limits("waited") == (policy.GATE_RATIO, policy.GATE_MIN_SECONDS)
    assert policy.gate_limits("samples")[1] == policy.GATE_MIN_COUNT


def test_a_wait_that_grew_fails_the_gate_by_its_time_floor(tmp_path, capsys):
    before = [_gil("a", 0, 0.0, gil_waiting=0.05), _wait("p.py:5#w", "a", 5, 0.05)]
    after = [_gil("a", 0, 0.0, gil_waiting=0.6), _wait("p.py:5#w", "a", 60, 0.6)]
    _facts(tmp_path / "a.jsonl", before)
    _facts(tmp_path / "b.jsonl", after)
    args = ["churn", "gate", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")]
    assert main(args) == 1
    out = capsys.readouterr().out
    assert "  gil a gil_waiting: 50 ms -> 600 ms (+550 ms, 12.00x; limits" in out
    assert "  gil_wait_site p.py:5#w waited: 50 ms -> 600 ms" in out
    assert "samples" not in out  # under the count floor
    assert main([*args, "--min-seconds", "1"]) == 0


def test_the_report_names_threads_queued_behind_the_gil(tmp_path, capsys):
    path = tmp_path / "f.jsonl"
    queued = {"cpu": 1.02, "samples": 90, "gil_waiting": 0.48, "serialized": 0.95}
    _facts(
        path,
        [_gil("a", 0, 0.0, parallelism=1.02, **queued), _wait("p.py:5#w", "a", 48, 0.48)],
    )  # fmt: skip
    assert main(["churn", "report", str(path)]) == 0
    text = capsys.readouterr().out
    assert (
        "the 1 tests whose threads queued behind the GIL longest (sampled every 10 ms; "
        "at least 20 ms of thread time):\n  a: 480 ms waiting for the GIL over 1000 ms; "
        "up to 2 threads, parallelism 1.02, serialized 95.0% of the time" in text
    )
    assert "  p.py:5#w: 480 ms in 48 samples; most in a\n    x += 1" in text


def test_a_policy_file_names_the_gil_settings(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text("gil-top = 3\ngil-min-ms = 5.0\ngate-min-seconds = 0.5\n")
    rules = policy.read_policy(path)
    assert (rules.gil_top, rules.gil_min_ms, rules.gate_min_seconds) == (3, 5.0, 0.5)


PROJECT = """
import ctypes
import ctypes.util
import threading
import time

LIBC = ctypes.PyDLL(ctypes.util.find_library("c"))


def hold(seconds):
    LIBC.usleep(int(seconds * 1e6))


def spin(seconds):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def spin_in_threads(seconds, count=2):
    threads = [threading.Thread(target=spin, args=(seconds,)) for _ in range(count)]
    for one in threads:
        one.start()
    for one in threads:
        one.join()
"""

TESTS = """
import os
import subprocess
import sys
import time

from proj import hold, spin_in_threads
from pysayme import gil


def test_threads():
    spin_in_threads(0.3)
    beat = gil._ACTIVE[os.getpid()]  # pylint: disable=protected-access
    end = time.monotonic() + 60
    while beat.held["samples"] < 5 and time.monotonic() < end:
        spin_in_threads(0.05)


def test_hold():
    hold(0.2)


def test_rest():
    time.sleep(0.2)


def test_child():
    subprocess.run([sys.executable, "-c", "import proj; proj.hold(0.2)"], check=True)
"""


def test_collect_end_to_end(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.pysayme]\n")
    (tmp_path / "proj.py").write_text(PROJECT)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_proj.py").write_text(TESTS)
    facts = collect(tmp_path, tmp_path / "f.jsonl", "--backend", "gil", passed=True)
    assert "gil" in facts.backends()
    head = next(h for h in facts.headers if h["backend"] == "gil")
    assert head["exactness"]["stalled"] == "sampled" and head["threshold"] == 0.02
    tests = "tests/test_proj.py::test_"
    assert facts.gils[tests + "hold"]["max_stall"] >= 0.15
    assert facts.gils[tests + "rest"]["ticks"] > 10
    lines = {r["line"].split("#")[0]: r for r in facts.gil_lines()}
    assert lines["proj.py:11"]["project"]
    assert lines["proj.py:11"]["source"] == "LIBC.usleep(int(seconds * 1e6))"
    assert set(lines["proj.py:11"]["tests"]) >= {tests + "hold", tests + "child"}
    assert head["sample"] == gil.SAMPLE_MS / 1e3
    assert facts.gils[tests + "threads"]["gil_waiting"] > 0
    waits = {r["line"].split("#")[0]: r for r in facts.gil_wait_lines()}
    spun = [waits[k] for k in ("proj.py:16", "proj.py:17") if k in waits]
    assert spun and all(r["project"] and tests + "threads" in r["tests"] for r in spun)
    assert len(facts.gil_workers) == 1
    worker = facts.gil_workers[0]
    assert worker["test"] == tests + "child" and worker["stalls"] >= 1
