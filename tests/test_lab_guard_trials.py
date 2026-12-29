"""Paired guard experiments against replayed, immutable program facts."""

import ast
import sys

import pytest

from tools.lab import corpus, experiment, facts, guarded
from tools.lab.__main__ import main


def _root(source):
    tree = facts.replay(
        row for table, row in facts.rows("p", source) if table == "operations"
    )
    root = tree.body[0].value
    return root, sorted(
        [n.op_id, "float"] for n in ast.walk(root) if isinstance(n, ast.Name)
    )


def test_arithmetic():
    root, checks = _root("a - (b / 2.0)")
    compute = guarded.specialize(root, checks)
    assert compute(7.5, 2.0) == 6.5
    assert compute(-0.0, 4.0) == -2.0
    assert compute(3, 4) == 1
    assert compute.fallbacks == 1
    assert guarded.trial(root, checks)["status"] == "guarded"
    assert guarded.trial(root, checks[:1])["status"] == "excluded"


@pytest.mark.parametrize(
    "source", ["f(x) + 1", "a.b + 1", "x ** 2", "a[1] + 2", "x + 's'", "x / 0"]
)
def test_excluded(source):
    root, checks = _root(source)
    assert guarded.trial(root, checks)["status"] == "excluded"


def test_protocols():
    root, checks = _root("x + 1")
    with pytest.raises(ValueError, match="scalar"):
        guarded.specialize(root, [[checks[0][0], "dynamic"]])
    for kind in ("bool", "complex"):
        assert guarded.trial(root, [[checks[0][0], kind]])["status"] == "guarded"


def test_run(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    pytest.importorskip("xdsl")
    source = "def f(xs, width: int):\n    for x in xs:\n        emit(x,width-1)"
    program = corpus.Program("project", "1", "example.py", "holdout", source, {})
    monkeypatch.setattr(corpus, "programs", lambda _: [program])
    for args in (
        ["extract", "example"],
        ["lower"],
        ["represent"],
        ["guards", "--number", "1"],
    ):
        monkeypatch.setattr(sys, "argv", ["lab", "--work", str(tmp_path), *args])
        main()
    report = experiment.read(tmp_path, "guards")
    summary = report["summary"]
    assert summary["static_loops"] == 0
    assert summary["with_guards"] == summary["timing"]["measured"] == 1
    (loop,) = report["loops"].values()
    (case,) = loop["roots"]
    assert case["trial"]["hits"] and case["trial"]["fallbacks"]
    assert not summary["failures"]
    monkeypatch.setattr(guarded.Specialization, "__call__", lambda self, *args: 0)
    assert guarded.run(tmp_path, None)["failures"] == list(report["loops"])


def test_no_candidates(tmp_path):
    experiment.save(tmp_path, "representation", {"loops": {}})
    assert guarded.run(tmp_path, None)["roots"] == 0
    with pytest.raises(ValueError, match="negative"):
        guarded.run(tmp_path, None, -1)
