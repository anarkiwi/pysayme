"""The worker-pool trace tools: trace, compare, replay and figure."""

import subprocess
import sys
from pathlib import Path

import pytest

from conftest import write_tree
from pysayme import probe, runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

# pylint: disable=wrong-import-position,wrong-import-order,import-error
import compare_traces
import replay_child
import trace_figure
import trace_workers


@pytest.fixture(name="traced")
def fixture_traced(tmp_path, monkeypatch):
    root = write_tree(
        tmp_path / "mods",
        {
            "tmods/__init__.py": "",
            "tmods/good.py": "def double(x):\n    return 2 * x\n",
        },
    )
    for name in ("_attempt", "map"):
        monkeypatch.setattr(runtime.Workers, name, getattr(runtime.Workers, name))
    trace_workers.install()
    tasks = [
        ((str(root), "tmods.good", "double"), ((),), (("int",),), 0),
        ((str(root), "tmods.missing", "nothing"), ((),), (("int",),), 0),
    ]
    paths = []
    for run in range(2):
        path = tmp_path / f"run{run}.jsonl"
        with open(path, "w", encoding="utf-8") as out:
            monkeypatch.setitem(trace_workers.STATE, "out", out)
            with runtime.Workers(probe.run, 1) as pool:
                pool.map(tasks, 30, desc="project behaviour", progress=False)
        paths.append(path)
    return paths


def test_trace_records_attempts_and_results(traced):
    rows = trace_figure.load(traced[0])
    tries = [r for r in rows if "attempt" in r]
    assert [r["why"] for r in tries] == ["ok", "none", "none"]
    assert tries[1]["pid"] != tries[2]["pid"]
    assert tries[0]["task"] == "tmods.good:double|0" and tries[0]["peak"] > 0
    res = compare_traces.results(traced[0])
    assert res[("project behaviour", "tmods.missing:nothing|0")] is None
    assert res[("project behaviour", "tmods.good:double|0")] is not None
    assert trace_workers.task_name("numpy") == "numpy"
    assert trace_workers.task_name((1,)).startswith("(1,)")


def test_compare_traces(traced, capsys):
    assert compare_traces.main([str(p) for p in traced]) == 0
    assert "{}" in capsys.readouterr().out
    one, two = (compare_traces.results(p) for p in traced)
    two[("verify", "x")] = "a"
    assert compare_traces.differing([one, two]) == [("verify", "x", [None, "a"])]


def test_replay_child(traced):
    rows = trace_figure.load(traced[0])
    first = next(r["pid"] for r in rows if "attempt" in r)
    tool = Path(replay_child.__file__)
    got = subprocess.run(
        [sys.executable, str(tool), str(traced[0]), str(first)],
        capture_output=True,
        text=True,
        check=True,
    )
    out = got.stdout.splitlines()
    assert out[0] == "tmods.good:double|0\tok"
    assert out[1].startswith("tmods.missing:nothing|0\traised ModuleNotFoundError")
    assert replay_child.child_tasks(traced[0], -1) == []


def test_trace_figure(traced, tmp_path):
    rows = trace_figure.load(traced[0])
    pid = next(r["pid"] for r in rows if "attempt" in r)
    out = tmp_path / "fig.png"
    args = [str(traced[0]), "project behaviour", str(1 << 30), str(out)]
    assert trace_figure.main(args + [str(pid)]) == 0
    assert out.stat().st_size > 0
    assert trace_figure.main(args) == 0
