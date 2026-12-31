"""Traced memory during main-thread waits in a focus run."""

# pylint: disable=protected-access
import sys
import threading
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

import pytest

from conftest import write_tree
from pysayme import focus_threads, peak


@pytest.fixture(name="project")
def fixture_project(tmp_path):
    return write_tree(
        tmp_path,
        {
            "pyproject.toml": "[tool.pysayme]",
            "proj.py": """
        def dispatch(lock):
            assert lock.acquire(timeout=10)

        def grow(start, allocated):
            assert start.wait(timeout=10)
            held = bytearray(1 << 20)
            allocated.wait(timeout=10)
            return len(held)
    """,
        },
    )


def test_focus_reports_project_workers_during_main_thread_wait(here):
    focus = peak.Focus("proj.py:dispatch")
    called = focus.called
    start = threading.Event()
    lock = threading.Lock()
    allocated = threading.Barrier(2, action=lock.release)

    def wake_workers(code, offset, function, arg):
        result = called(code, offset, function, arg)
        if code is here.dispatch.__code__ and focus.wait is not None:
            start.set()
        return result

    focus.called = wake_workers
    with lock, ThreadPoolExecutor(max_workers=2) as pool:
        workers = [pool.submit(here.grow, start, allocated) for _ in range(2)]
        assert focus.start()
        try:
            here.dispatch(lock)
            assert [w.result(timeout=10) for w in workers] == [1 << 20] * 2
        finally:
            focus.stop()
    best = next(iter(focus.records()))
    ((line, size, counts),) = best["worker_peaks"]
    assert line.startswith("proj.py:")
    assert size >= 2 << 20
    assert counts == {"proj.py:grow": 2}
    site = f"proj.py:{here.grow.__code__.co_firstlineno + 2}"
    assert sum(size for place, _, size in best["live"] if place == site) >= 2 << 20
    report = "\n".join(peak._focus_lines(best))
    assert "2 worker threads observed near peak: proj.py:grow (2)" in report
    assert "peak inside lock.acquire" not in report


def test_waits_without_worker_evidence_are_not_charged_to_the_lock():
    assert focus_threads.waiting(threading.Lock().acquire)
    assert focus_threads.waiting(type(threading.RLock()).acquire)
    assert not focus_threads.waiting(threading.Lock().release)
    assert not focus_threads.waiting(sum)
    assert not focus_threads.waiting(type)
    focus = {"live": [], "c_peaks": [], "worker_peaks": [["proj.py:4", 1 << 20, {}]]}
    assert peak._focus_lines(focus) == [
        "    traced peak while main thread waited at proj.py:4: +1.0 MiB"
    ]


def test_wait_tracks_live_high_and_ignores_later_releases(here, monkeypatch):
    reached = iter([(100, 100), (500, 600), (500, 620), (10, 650)])
    monkeypatch.setattr(focus_threads.guard, "traced", lambda: next(reached))
    wait = focus_threads.Wait(peak.naming.Names(), 200)
    worker = SimpleNamespace(f_code=here.grow.__code__, f_back=None)
    other = SimpleNamespace(f_code=here.dispatch.__code__, f_back=None)
    library = SimpleNamespace(f_code=threading.current_thread.__code__, f_back=worker)
    frames = {threading.get_ident(): worker, 1: library, 2: other}
    monkeypatch.setattr(sys, "_current_frames", lambda: frames)
    wait.observe()
    assert not wait.workers
    wait.observe()
    assert wait.workers == {"proj.py:grow": 1, "proj.py:dispatch": 1}
    frames.clear()
    wait.observe()
    assert len(wait.workers) == 2


def test_frame_access_can_be_unavailable(monkeypatch):
    def denied():
        raise RuntimeError("frame audit denied")

    monkeypatch.setattr(sys, "_current_frames", denied)
    assert not focus_threads.workers(peak.naming.Names())


def test_worker_snapshot_thresholds_grow_per_thread(monkeypatch):
    focus = peak.Focus("proj.py:dispatch")
    focus.active = True
    taken = []
    monkeypatch.setattr(peak, "_traced", lambda: (current, current))
    monkeypatch.setattr(
        peak.tracemalloc, "take_snapshot", lambda: taken.append(current)
    )
    for count in range(1, 11):
        current = count * peak.BLOCK
        focus._worker()
    assert taken == [n * peak.BLOCK for n in (1, 2, 4, 8)]
    monkeypatch.setattr(peak, "_ident", lambda: -1)
    focus._worker()
    assert taken[-1] == 10 * peak.BLOCK


def test_worker_snapshot_deducts_older_allocations(here):
    frame = peak.tracemalloc.Frame((here.grow.__code__.co_filename, 6))
    old = SimpleNamespace(size=512, traceback=(frame,))
    new = SimpleNamespace(size=768, traceback=(frame,))
    before = SimpleNamespace(statistics=lambda _: [old])
    after = SimpleNamespace(statistics=lambda _: [new])
    result = focus_threads.allocations(
        after, before, {here.grow.__code__}, 128, lambda _: False
    )
    assert list(result) == [([frame], 256)]
