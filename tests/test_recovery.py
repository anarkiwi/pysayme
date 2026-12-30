"""A killed collector retains completed tests and reports the evidence for its exit."""

import signal
import subprocess

import pytest

from pysayme import cgroup, churn, cli, recovery

PROJECT = """
import numpy as np

def buffer():
    return np.arange(300000).copy()
"""
TESTS = """
import os
import signal
from project import buffer

def test_first():
    assert len(buffer()) == 300000

def test_second():
    assert len(buffer()) == 300000

def test_interrupted():
    os.kill(os.getpid(), signal.SIGKILL)
"""


def collect(path, backend, *options):
    return cli.main(
        ["churn", "collect", "--backend", backend, "--facts", str(path),
         *options, "--", "-p", "no:pysayme", "-o", "addopts=", "-q", "tests"]
    )  # fmt: skip


@pytest.mark.parametrize(
    "backend", ["process", "memray", "tracemalloc", "arrays", "copies", "gil"]
)
def test_interrupted_collection_keeps_only_finished_tests(
    tmp_path, monkeypatch, capsys, backend
):
    if backend == "memray":
        pytest.importorskip("memray")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text("[tool.pysayme]\n")
    (tmp_path / "project.py").write_text(PROJECT)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_work.py").write_text(TESTS)
    counts = iter([3, 4])
    monkeypatch.setattr(cgroup, "oom_kills", lambda: next(counts))
    path = tmp_path / "facts.jsonl"
    assert collect(path, backend, "--repeat", "3") == 2
    err = capsys.readouterr().err
    assert "SIGKILL" in err and "oom_kill 3 -> 4" in err
    assert "test_work.py::test_interrupted" in err
    assert f"partial facts saved to {path}" in err
    facts = churn.load(path)
    assert len(facts.headers) == 1 and facts.headers[0]["partial"]
    assert not facts.noise_runs
    if backend == "tracemalloc":
        assert facts.totals["project.py:buffer"][0] == 2
        assert facts.funcs["project.py:buffer"]["calls"] == 2
    elif backend in ("copies", "arrays"):
        profiles = facts.copies if backend == "copies" else facts.arrays
        assert any(row["calls"] == 2 for row in profiles.values())
    else:
        tests = {"memray": facts.tests, "gil": facts.gils, "process": facts.processes}[
            backend
        ]
        assert {name.split("::")[-1] for name in tests} == {"test_first", "test_second"}
        if backend == "memray":
            assert facts.volumes["project.py:buffer"]["self"] >= 2 * 300000 * 8
    assert cli.main(["churn", "report", str(path)]) == 0
    assert cli.main(["churn", "verdicts", str(path)]) == 2
    assert cli.main(["churn", "gate", str(path), str(path)]) == 2
    assert "incomplete collection" in capsys.readouterr().err


def test_kill_before_first_result_does_not_claim_a_file_or_oom(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "absent.jsonl"
    monkeypatch.setattr(cgroup, "oom_kills", lambda: 7)
    monkeypatch.setattr(
        cli, "_pytest", lambda *args: subprocess.CompletedProcess([], -signal.SIGKILL)
    )
    assert collect(path, "process") == 2
    out, err = capsys.readouterr()
    assert "SIGKILL" in err and "no facts" in err
    assert "oom_kill" not in err and str(path) not in out + err
    assert not path.exists()


def test_incomplete_worker_write_preserves_append_destination(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv(recovery.DIRECTORY, str(tmp_path))
    journal = recovery.Journal()
    journal.begin("first")
    journal.write([churn.header(0)])
    journal.begin("second")
    with journal.path.open("ab") as stream:
        stream.write(b'[{"kind":')
    path = tmp_path / "recovered"
    assert recovery.interrupted(tmp_path, 1, None, path)
    assert "second" in capsys.readouterr().err
    target = tmp_path / "old"
    target.write_text("original")
    recovery.preserve(path, target, True)
    assert target.read_text() == "original"
    [partial] = tmp_path.glob("old.partial-*")
    assert churn.load(partial).headers[0]["partial"]
