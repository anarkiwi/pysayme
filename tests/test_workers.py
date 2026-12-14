"""The churn backends follow the worker processes a test starts (pysayme.workers)."""

import json
import os

import pytest

from conftest import collect, write_tree
from pysayme import churn, process, trace, workers

WORKERS = {
    "proj.py": """
        import numpy as np


        def made(n):
            return np.arange(float(n))


        def work(n):
            narrow = made(n).astype(np.float32)
            return float(narrow.sum())
    """,
    "tests/test_proj.py": """
        import multiprocessing

        from proj import work


        def run(method):
            pool = multiprocessing.get_context(method).Pool(1)
            try:
                return pool.map(work, [1 << 16])
            finally:
                pool.close()  # the worker leaves when told: terminate would kill it
                pool.join()


        def test_spawned():
            assert run("spawn") == [float(sum(range(1 << 16)))]


        def test_forked():
            assert run("fork") == [float(sum(range(1 << 16)))]
    """,
}


def _ran_in_workers(facts, backend) -> bool:
    """Whether `backend`'s own records show ``proj.work``'s calls, which only the
    workers made."""
    if backend == "tracemalloc":
        return "proj.py:made" in facts.funcs
    if backend == "arrays":
        return any(key[0] == "proj.py:made" for key in facts.arrays)
    if backend == "copies":
        return any(c["callable"] == "ndarray.astype" for c in facts.copies.values())
    if backend == "memray":
        return any(s["func"] == "proj.py:made" for s in facts.sites.values())
    return True  # process: the workers' own records are its facts


@pytest.mark.parametrize(
    "backend", ["tracemalloc", "arrays", "copies", "process", "memray"]
)
def test_a_spawned_and_a_forked_worker_write_their_own_facts(tmp_path, backend):
    if backend == "memray":
        pytest.importorskip("memray")
    write_tree(tmp_path, WORKERS)
    facts = collect(
        tmp_path, tmp_path / "f.jsonl", "--backend", backend, "--min-bytes", "0",
        passed=True,
    )  # fmt: skip
    started = {r["start"]: r for r in facts.workers}
    assert set(started) == {"spawn", "fork"}, facts.workers
    assert started["spawn"]["test"] == "tests/test_proj.py::test_spawned"
    assert started["fork"]["test"] == "tests/test_proj.py::test_forked"
    for record in facts.workers:
        assert record["parent"] != record["pid"] and record["backend"] == backend
        assert record["minor_faults"] > 0
    # Each worker wrote its own run header, after the test process's.
    assert len(facts.headers) >= 3
    assert _ran_in_workers(facts, backend)
    if backend == "process":
        assert all("children_minor_faults" in r for r in facts.processes.values())


def test_no_children_follows_nothing(tmp_path):
    write_tree(tmp_path, WORKERS)
    facts = collect(
        tmp_path, tmp_path / "f.jsonl", "--backend", "arrays", "--no-children",
        passed=True,
    )  # fmt: skip
    assert not facts.workers and not facts.arrays


def test_a_worker_record_is_kept_apart_from_the_tests():
    facts = churn.Facts()
    record = {"kind": "process", "test": "t", "parent": 1, "pid": 2, "start": "fork"}
    facts.add({**record, **dict.fromkeys(churn.PROCESS_COUNTS, 1)}, 0)
    assert facts.workers and not facts.processes


def test_a_test_s_children_see_the_backend_and_the_test(monkeypatch, tmp_path):
    monkeypatch.delenv(workers.ENV, raising=False)
    monkeypatch.setenv("PYTHONPATH", "elsewhere")
    follow = workers.Follow({"backend": "process", "path": str(tmp_path / "f")})
    follow.pytest_runtest_logstart("t::one", None)
    spec = json.loads(os.environ[workers.ENV])
    assert spec["test"] == "t::one" and spec["backend"] == "process"
    assert os.environ["PYTHONPATH"].split(os.pathsep)[1] == "elsewhere"
    follow.pytest_runtest_logfinish("t::one", None)
    assert workers.ENV not in os.environ and os.environ["PYTHONPATH"] == "elsewhere"


def test_a_child_writes_once_and_a_dropped_one_never(monkeypatch, tmp_path):
    out = tmp_path / "f.jsonl"
    spec = {"backend": "process", "path": str(out), "floor": 0, "test": "t"}
    monkeypatch.setenv(workers.ENV, json.dumps(spec))
    monkeypatch.setattr(workers, "_RUNNING", [None])
    monkeypatch.setattr(trace, "on_exit", lambda leave: None)
    workers.start_child()
    child = workers._RUNNING[0]  # pylint: disable=protected-access
    child.leave()
    child.leave()
    facts = churn.load(out)
    assert [r["start"] for r in facts.workers] == ["spawn"]
    assert facts.headers[0]["backend"] == process.BACKEND
    workers.start_child()
    workers.drop()
    workers.drop()
    assert len(churn.load(out).workers) == 1
