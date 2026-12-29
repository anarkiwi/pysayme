"""Structural preservation, graph edges and uncertainty accounting."""

import ast
import sys

import pytest

from tools.lab import corpus, experiment, facts
from tools.lab.__main__ import main

pytest.importorskip("duckdb")
pytest.importorskip("xdsl")
ir = pytest.importorskip("tools.lab.representation")

SOURCE = """import numpy as np
def finish(): return 1
def f(data: np.ndarray):
    for i in data:
        while i:
            if np.zeros(2)[i]:
                break
            i = change(i)
    else:
        try:
            yield None
        finally:
            finish()
"""


def test_structural_replay(tmp_path, monkeypatch):
    program = corpus.Program("example", "rev", "a.py", "holdout", SOURCE, {})
    monkeypatch.setattr(corpus, "programs", lambda _: [program])
    for args in (
        ["extract", "example"],
        ["lower"],
        ["represent", "--emit", "--project", "example"],
    ):
        monkeypatch.setattr(sys, "argv", ["lab", "--work", str(tmp_path), *args])
        main()
    report = experiment.read(tmp_path, "representation")
    outer, inner = sorted(report["loops"].values(), key=lambda r: r["location"])
    assert inner["parent"] is not None and outer["parent"] is None
    assert inner["array_accesses"] == 1
    assert outer["unsupported"]
    assert report["summary"]["loops"] == 2
    assert report["summary"]["linked_calls"] == report["summary"]["call_effects"] == 1
    (call,) = outer["calls"].values()
    assert call["value"] == "int" and call["effect"] == "pure"
    assert len(inner["gaps"]["effect/Call"]) == 2
    assert "effect/Call" not in outer["gaps"]
    assert "type/Name" in (tmp_path / "representation.md").read_text()
    text = (tmp_path / "ir" / f"{program.key}.mlir").read_text()
    assert "iter/next" in text and "truth" in text
    check_module(text, program)
    with pytest.raises(ValueError, match="unknown project"):
        ir.run(tmp_path, ["missing"])
    experiment.save(tmp_path, "holdout", {"cases": {}, "rejected": []})
    with pytest.raises(ValueError, match="inventory"):
        ir.run(tmp_path, ["missing"])


def check_module(text, program):
    context = pytest.importorskip("xdsl.context").Context()
    context.load_dialect(pytest.importorskip("xdsl.dialects.builtin").Builtin)
    for cls in (ir.Syntax, ir.Flow, ir.Step):
        context.load_op(cls)
    module = pytest.importorskip("xdsl.parser").Parser(context, text).parse_module()
    module.verify()
    syntax, *graphs = module.ops
    tree = facts.replay([(program.key, *row) for row, _ in ir.occurrences(syntax)])
    assert ast.dump(tree, include_attributes=True) == ast.dump(
        ast.parse(SOURCE), include_attributes=True
    )
    assert any(
        len(edges) > 1 for graph in graphs for *_, edges in ir.recover_flow(graph)[1]
    )
    with pytest.raises(ValueError, match="syntax loss"):
        ir._measure(syntax, [()], {})  # pylint: disable=protected-access
