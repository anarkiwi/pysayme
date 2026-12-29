"""Representation opportunities are conditional, distinct-loop estimates."""

import json
import sys

import pytest

from tools.lab import discovery, experiment, frontier
from tools.lab.__main__ import main


def test_alternatives_and_joint_requirements():
    alternatives = [
        [("a", "b"), ("c",)],
        [("a", "b")],
        [("a", "b")],
        [("c",)],
        [("a",), ("c",)],
    ]
    points = frontier.solve(alternatives, {"c": 3})
    assert [(p["cost"], p["additional"]) for p in points] == [(1, 1), (2, 4), (5, 5)]
    assert points[1]["capabilities"] == ["a", "b"]
    assert not frontier.solve([], {})


def test_frontier_can_replace_an_earlier_choice():
    options = [[("a",)]] * 2 + [[("b", "c")]] * 3
    points = frontier.solve(options, {})
    assert [p["capabilities"] for p in points] == [["a"], ["b", "c"], ["a", "b", "c"]]


@pytest.mark.parametrize("costs", [{"other": 1}, {"x": True}, {"x": 0}, {"x": 1.5}, []])
def test_bad_costs(costs):
    with pytest.raises(ValueError, match="positive integer"):
        frontier.solve([[("x",)]], costs)


def test_exclusions_and_deduplication():
    pytest.importorskip("duckdb")

    def row(number, task, *needs, barriers=()):
        return {
            "program": "p",
            "op": number,
            "task": task,
            "location": f"app/a.py:{number}",
            "reason": "rejected",
            "needs": list(needs),
            "barriers": list(barriers),
        }

    data = {
        "cases": {
            "ok": {"program": "p", "op": 1, "task": "index", "location": "app/a.py:1"}
        },
        "rejected": [
            row(1, "scalar", "x"),
            row(2, "scalar", "x"),
            row(2, "index", "y"),
            row(3, "scalar", "x", barriers=["alias"]),
            row(4, "index", "integer operand evidence"),
        ],
    }
    with pytest.raises(ValueError, match="unknown project"):
        discovery.diagnose(data, ["absent"])
    diagnosis = discovery.diagnose(data, ["app"])
    assert diagnosis["covered"] == 1
    assert diagnosis["clusters"][0]["witness"] == "app/a.py:2"
    assert diagnosis["clusters"][0]["size"] == 2
    plan = discovery.recommend(diagnosis, {"y": 2})
    assert plan["frontier"] == [
        {"cost": 1, "additional": 1, "capabilities": ["x"], "loops": ["p:2"]}
    ]
    assert "alias" in "\n".join(discovery.lines(diagnosis, plan))


def test_discovery_without_mlir(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["lab", "--work", str(tmp_path), *args])
        main()

    manifest = tmp_path / "programs.toml"
    source = """def f(a, n):
    for i, item in enumerate(a):
        consume(a[i+1])
    for i in range(n):
        consume(a[i+1])
"""
    spec = f"""[[case]]
family = "sample"
name = "two"
split = "holdout"
expected = {{}}
source = '''{source}'''
"""
    manifest.write_text(spec)
    run("extract", str(manifest))
    run("lower", "--disable", "enumerate induction")
    run("diagnose", "--project", "sample")
    costs = tmp_path / "costs.json"
    costs.write_text(json.dumps({"enumerate induction": 4}))
    run("recommend", "--costs", str(costs))
    run("report")
    text = (tmp_path / "report.md").read_text()
    assert "1/2" in text and "Cost 4" in text and "+1 loop" in text
    assert "sample/two:2" in text
    run("diagnose")
    with pytest.raises(ValueError, match="stale recommendations"):
        run("report")
    (tmp_path / "holdout.json").write_text("{}")
    with pytest.raises(ValueError, match="stale diagnosis"):
        experiment.recommend(tmp_path, {})
