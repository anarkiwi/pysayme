"""Control flow, evaluation order and structural model boundaries."""

import os
import sys

import pytest

from pysayme import Config, vectorize
from tools.lab import corpus, design, experiment, facts, pipeline, store, structured
from tools.lab.__main__ import main
from tools.lab.design import _variants


def _models(source):
    tree = facts.replay(
        row for table, row in facts.rows("key", source) if table == "operations"
    )
    scope = next(vectorize.scopes(tree, Config()))[-1]
    return _variants(scope, next(iter(scope.iterations())))


def test_alternative_append_models():
    source = "out = []\nfor x in xs: out.append(x)"
    special, generic = _models(source)
    assert special.features == {"collections", "iteration"}
    assert generic.features == {"calls", "iteration"}
    assert "py_list_append" in special.ir("f")
    assert "py_invoke" in generic.ir("f")
    (minimal,) = _models(source.replace("append(x)", "append(f(x))"))
    assert minimal.features == {"calls", "iteration"}
    (unknown,) = _models("for x in xs: out.append(x)")
    assert unknown.features == {"calls", "iteration"}


def test_conditional_evaluation():
    source = """
for i in range(10):
    if x and (y or check()):
        z = a or b
    else:
        z = c if i < 2 else -i
"""
    (model,) = _models(source)
    body = "\n".join(model.body)
    assert model.features == {"calls", "branches"}
    assert body.count("scf.if") == 5
    assert body.count("py_truth") == 5
    assert body.index("scf.if") < body.index("py_invoke")
    assert "-> (i1)" in body and "-> (i64)" in body
    assert body.index("py_Lt") < body.index("py_USub")


def test_guarded_tail():
    source = """
for x in xs:
    if x:
        if stop(x): continue
    out.append(x)
"""
    (model,) = _models(source)
    body = "\n".join(model.body)
    assert body.count("scf.if") == 3
    assert body.count("py_invoke") == 2
    assert (
        body.index("constant false") < body.rindex("scf.if") < body.rindex("py_invoke")
    )
    assert "branches" in model.features


def test_stores_and_augmented_target_evaluation():
    source = """
for i in range(n):
    a[f()] += g()
    b.x *= 2
    b.y = a[i:4]
"""
    (model,) = _models(source)
    body = "\n".join(model.body)
    assert body.count("py_invoke") == 2
    assert body.index("py_invoke") < body.index("py_getitem") < body.rindex("py_invoke")
    assert body.index("py_inplace_Add") < body.index("py_setitem")
    assert body.count("py_setattr") == 2
    assert "py_slice" in body


@pytest.mark.parametrize(
    "source,kind",
    [
        ("for x in xs:\n continue\n f(x)", "Continue"),
        ("for x in xs: y = [z for z in x]", "ListComp"),
        ("for x in xs: f(**x)", "Call"),
        ("for x, *y in xs: pass", "Tuple"),
        ("for x in xs:\n for y in x: break", "Break"),
        ("for x in xs: pass\nelse: raise Error", "Raise"),
    ],
)
def test_no_partial_matches(source, kind):
    with pytest.raises(structured.Unsupported, match=kind):
        _models(source)


_SOURCE = """
for (a,b) in items:
    result = {a: [b, a+b]}
    while b:
        b -= 1
    else:
        log(a, value=b)
for i in range(5):
    y = i + 1
for x in xs:
    if x: break
"""


def test_corpus(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    programs = [
        corpus.Program("app", "1", "app.py", "holdout", _SOURCE, {}),
        corpus.Program("other", "2", "b.py", "train", "for i in range(4): pass", {}),
    ]
    monkeypatch.setattr(corpus, "programs", lambda _: programs)
    store.extract(None, tmp_path / "facts")
    for args in (["lower"], ["design", "--project", "app", "--emit"]):
        monkeypatch.setattr(sys, "argv", ["lab", "--work", str(tmp_path), *args])
        main()
    data = experiment.read(tmp_path, "design")
    rows = sorted(
        data["loops"].values(), key=lambda row: int(row["location"].split(":")[-1])
    )
    assert len(rows) == 4
    assert rows[0]["bundles"] == [["calls", "collections", "iteration", "nesting"]]
    assert rows[1]["bundles"] == [["calls", "iteration"]]
    assert rows[2]["accepted"] == ["scalar"] and rows[2]["bundles"] == [[]]
    assert rows[3]["blockers"] == ["Break"] and not rows[3]["witnesses"]
    assert data["summary"]["witnesses"] == 3
    assert "verified_ir" not in data["summary"]
    assert "py_unpack" in (tmp_path / "design.mlir").read_text()
    with pytest.raises(ValueError, match="unknown project"):
        design.run(tmp_path, ["missing"])
    if os.getenv("LAB_OPT"):
        design.run(tmp_path, [], os.environ["LAB_OPT"])
        assert experiment.read(tmp_path, "design")["summary"]["verified_ir"] == 4


@pytest.mark.skipif(not os.getenv("LAB_OPT"), reason="MLIR lab integration")
def test_verify_nested_structures():
    source = """
for x in xs:
    for j in range(3):
        if j == 1: continue
        if x and j: out[j] = f(x) if j else x
"""
    (model,) = _models(source)
    verified, _ = pipeline.verify({"nested": model.ir("nested")}, os.environ["LAB_OPT"])
    assert "scf.while" in verified["nested"] and "scf.for" in verified["nested"]
