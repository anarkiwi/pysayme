"""Check isolated-frame assumptions and compare candidate sites across modules."""

import ast
import os
import sys

import pytest

from pysayme import Config, vectorize
from tools.lab import corpus, experiment, facts, source_use, store, structured
from tools.lab.__main__ import main

pytest.importorskip("xdsl")
from tools.lab import frame_use, usefulness  # pylint: disable=wrong-import-position
from tools.lab.usefulness import _join  # pylint: disable=wrong-import-position

_OPT = os.getenv("LAB_OPT")
_MLIR = pytest.mark.skipif(not _OPT, reason="MLIR lab integration")


def _model(source):
    tree = facts.replay(
        row for table, row in facts.rows("key", source) if table == "operations"
    )
    scope = list(vectorize.scopes(tree, Config()))[-1][-1]
    loop = next(iter(scope.iterations()))
    model = structured.Model(scope, set())
    model.loop(loop)
    info = {n.op_id: n for n in ast.walk(loop)}, source_use.local_names(scope)
    return model.ir("sample"), info


@_MLIR
def test_reused_loads_and_lookups():
    source = """
def f(xs, a):
    for i in xs:
        y = a[i] + a[i]
        observe(y)
        z = a.x + a.x
        use(z)
"""
    module, info = _model(source)
    nodes, _ = info
    result = frame_use.evaluate({"sample": module}, {"sample": info}, _OPT)[0]["sample"]
    pairs = [
        (ast.unparse(nodes[b]), ast.unparse(nodes[a])) for a, b in result["lookups"]
    ]
    assert pairs == [("a[i]", "a[i]"), ("a.x", "a.x")]
    forwarded = {nodes[a].id for a, _ in result["forwarded"]}
    assert forwarded == {"a", "i", "y", "z"}
    with pytest.raises(ValueError, match="identity"):
        frame_use.evaluate({"wrong": module}, {}, _OPT)


@_MLIR
def test_reassignment_and_barriers():
    source = """
def f(xs, x, a, b):
    for i in xs:
        old = x
        if i: x = a
        use(x)
        x = b
        append(x)
        use(a[0], change(), a[0], a[False])
"""
    module, info = _model(source)
    nodes, _ = info
    result = frame_use.evaluate({"sample": module}, {"sample": info}, _OPT)[0]["sample"]
    assert not result["lookups"]
    assert [
        (nodes[site].lineno, nodes[origin].lineno)
        for site, origin in result["forwarded"]
        if nodes[site].id == "x"
    ] == [(8, 7)]


def test_empty_and_overlapping_alternatives():
    assert frame_use.evaluate({}, {}, None) == ({}, {})
    rows = {
        "p:1": {
            "modules": ["one", "two"],
            "reviews": [],
            "own": {3, 4},
            "duplicates": [[3, 4]],
            "cfg": "supported",
            "project": "app",
            "advice": [],
            "accepted": [],
            "generic": True,
        }
    }
    hit = {"forwarded": [[2, 1]], "lookups": [[4, 3]]}
    frame = dict.fromkeys(("one", "two"), hit)
    metadata = dict.fromkeys(frame, ({4: ast.Name(id="a", lineno=5)}, {}))
    _join(rows, frame, metadata)
    changes = {
        "combined": dict.fromkeys(
            frame, {"removed": ["py_load_2"], "hoisted": [], "plumbing": True}
        )
    }
    totals = usefulness.summarize(rows, changes, frame)
    assert totals["native"]["combined"]["removed"] == 1
    assert totals["modeled_reviews"]["repeated lookup"] == 1
    assert len(rows["p:1"]["reviews"]) == totals["frame"]["sites"] == 1


@_MLIR
def test_cli(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    source = """
def f(xs):
    out = []
    for x in xs:
        out.append(x)
    for x in xs:
        if x: break
        tmp = work(x)
    return out
"""
    programs = [
        corpus.Program("app", "1", "a.py", "holdout", source, {}),
        corpus.Program("train", "2", "b.py", "train", "pass", {}),
    ]
    monkeypatch.setattr(corpus, "programs", lambda _: programs)
    store.extract(None, tmp_path / "facts")
    for action in ("lower", "audit", "design", "usefulness"):
        monkeypatch.setattr(
            sys, "argv", ["lab", "--work", str(tmp_path), "--opt", _OPT, action]
        )
        main()
    report = experiment.read(tmp_path, "usefulness")
    summary = report["summary"]
    assert summary["modeled"] == 1 and summary["inventory"] == 2
    assert summary["modeled_reviews"]["list construction"] == 1
    assert summary["unmodeled_reviews"]["unused binding"] == 1
    assert summary["modules"] == 2
    assert "list construction" in (tmp_path / "usefulness.md").read_text()
    experiment.save(tmp_path, "audit", {"loops": {}})
    with pytest.raises(ValueError, match="audit mismatch"):
        usefulness.run(tmp_path, _OPT)
    experiment.save(tmp_path, "design", {"loops": {}})
    with pytest.raises(ValueError, match="design mismatch"):
        usefulness.run(tmp_path, _OPT)


@_MLIR
def test_forwarded_alias_distinguishes_different_lookup_syntax():
    source = """
def f(xs, obj):
    for i in xs:
        alias = obj
        use(obj[i] + alias[i])
"""
    module, info = _model(source)
    result, verified = frame_use.evaluate({"sample": module}, {"sample": info}, _OPT)
    ((later, earlier),) = result["sample"]["lookups"]
    nodes, _ = info
    assert ast.unparse(nodes[earlier]) == "obj[i]"
    assert ast.unparse(nodes[later]) == "alias[i]"
    assert verified["sample"].count("call @py_getitem_") == 2
