"""Timing estimates and a cumulative deadline for isolated probe replays."""

import os
import sys
from types import SimpleNamespace

import pytest

from conftest import launch, write_tree
from pysayme import churn, probe_time, probes
from pysayme.cli import main


def test_probe_estimate_uses_fills_axes_and_parallelism(capsys, monkeypatch):
    now = 0
    monkeypatch.setattr(probe_time, "time", SimpleNamespace(monotonic=lambda: now))
    budget = probe_time.Budget(80)
    budget.begin()
    now = 2
    item = SimpleNamespace(nodeid="t::arrays")
    selected = [("x", {"dtype": "<f8", "ndim": 2}), ("y", {"dtype": "|b1", "ndim": 1})]
    budget.estimate(item, selected, 2, False, 4, 3)
    out = capsys.readouterr().err
    assert "estimated upper limit 28.0s for up to 25 more replays" in out
    assert "78.00s budget left" in out
    budget.estimate(item, selected, 2, True, 4, 3)
    assert (
        "estimated upper limit 8.0s for up to 6 more replays" in capsys.readouterr().err
    )


def test_deadline_keeps_completed_arrays_and_excludes_ordinary_test_time(monkeypatch):
    now = 0
    monkeypatch.setattr(probe_time, "time", SimpleNamespace(monotonic=lambda: now))
    prober = probes.Prober(budget=3)
    candidate = {"dtype": "|b1", "ndim": 1, "bytes": 4096, "shape": [4096], "first": 0}

    def observe(_item, _target, _floor):
        nonlocal now
        now += 1
        return {
            "outcome": [["call", "passed"]],
            "passed": True,
            "applied": 1,
            "prints": [],
            "candidates": {("p:f", i): candidate for i in (0, 1)},
        }

    prober.run = observe
    prober.probe(SimpleNamespace(nodeid="first"))
    assert prober.rows[0]["void"]
    assert prober.rows[1]["why"] == "budget" and prober.rows[1]["index"] == 1
    now += 10
    prober.probe(SimpleNamespace(nodeid="second"))
    assert prober.rows[2]["why"] == "budget"
    assert now == 13


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_invalid_budget_preserves_facts(tmp_path, value):
    path = tmp_path / "facts"
    path.write_text("original")
    args = ["churn", "collect", "--backend", "probes", "--facts", str(path)]
    assert main([*args, "--probe-budget", value]) == 2
    assert path.read_text() == "original"


@pytest.mark.parametrize("seconds", ["60", "0.000001"])
def test_estimate_visible_with_default_capture_and_budget_stops_replays(
    tmp_path, seconds
):
    write_tree(
        tmp_path,
        {
            "proj.py": """
                import numpy as np
                def make():
                    return np.arange(8192)
                def compute():
                    return len(make())
            """,
            "test_example.py": """
                from proj import compute
                def test_array():
                    assert compute() == 8192
            """,
        },
    )
    path = tmp_path / "facts"
    env = {**os.environ, "PYTEST_ADDOPTS": "", "OPENBLAS_NUM_THREADS": "1"}
    result = launch(
        [sys.executable, "-m", "pysayme.cli", "churn", "collect", "--facts", str(path),
         "--backend", "probes", "--probe-budget", seconds, "--void-only", "--", "-q",
         "-p", "no:pysayme", "-o", "addopts=", "test_example.py"],
        cwd=tmp_path, env=env, check=True,
    )  # fmt: skip
    facts = churn.load(path)
    if seconds == "60":
        assert "up to 5 more replays" in result.stdout
        assert facts.probes[0]["void"]
    else:
        assert facts.skipped[0]["why"] == "budget"
        assert not facts.probes
    assert "1 passed" in result.stdout


@pytest.mark.parametrize("deadline", [None, 0])
def test_fork_receives_result_or_terminates_on_budget(monkeypatch, deadline):
    signals = []
    child = SimpleNamespace(
        read=os.read,
        close=os.close,
        kill=lambda pid, sig: signals.append((pid, sig)),
        waitpid=lambda pid, _: (pid, int(bool(signals))),
    )
    monkeypatch.setattr(probe_time, "os", child)
    read, write = os.pipe()
    os.write(write, b"data")
    os.close(write)
    result = probe_time.receive(read, 41, deadline)
    if deadline is None:
        assert result == b"data" and not signals
    else:
        assert result is None
        assert signals == [(41, probe_time.signal.SIGKILL)]


def test_estimate_updates_with_observed_array_cost(capsys, monkeypatch):
    now = 0
    monkeypatch.setattr(probe_time, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(probes, "time", probe_time.time)
    prober = probes.Prober(void_only=True)
    base = {"ndim": 1, "shape": [4096], "first": 0}

    def observe(_item, target, _floor):
        nonlocal now
        now += 2 if target else 10
        return {
            "outcome": [["call", "passed"]],
            "passed": True,
            "applied": 1,
            "prints": [],
            "candidates": {
                ("p:f", 0): dict(base, dtype="<f4", bytes=16384),
                ("p:f", 1): dict(base, dtype="|b1", bytes=4096),
            },
        }

    prober.run = observe
    prober.probe(SimpleNamespace(nodeid="t"))
    out = capsys.readouterr().err
    assert "estimated upper limit 60.0s for up to 6 more replays" in out
    assert "1/2 arrays processed in 8.00s, estimated 2.0s remaining" in out
    assert "2/2 arrays processed in 10.00s, estimated 0.0s remaining" in out
