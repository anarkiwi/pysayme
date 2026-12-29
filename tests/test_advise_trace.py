"""Production advisor decisions on the original analyzer's syntax nodes."""

import ast
import json

import pytest

from pysayme import Config, advise, vectorize


def _trace(source, profile=None):
    cfg = Config()
    tree = ast.parse(source)
    scopes = list(vectorize.scopes(tree, cfg))
    trace = {}
    items = advise.trace_loops(tree, "audit.py", cfg, scopes, trace, profile=profile)
    assert items == advise.scan(source, "audit.py", cfg, profile=profile)
    assert trace.keys() == {n for _, _, sc in scopes for n in sc.iterations()}
    assert "source" not in json.dumps(list(trace.values()))
    return [trace[n] for n in sorted(trace, key=lambda n: n.lineno)]


@pytest.mark.parametrize(
    "statement,reason",
    [
        ("for i in range(3): print(i)", "below minimum trip count"),
        ("for i in xs: y.flag = i", "shared write"),
        ("for i in xs: return i", "early exit or suspension"),
        ("for i in xs: pass", "below iteration cost"),
        ("while True: break", "early exit or suspension"),
        ("for i in xs: y = update(y,i)", "carried below serial cost"),
        ("for i in range(64): x = np.sin(i) + np.cos(i)", "below total cost"),
    ],
)
def test_abstention(statement, reason):
    (record,) = _trace(f"import numpy as np\ndef f(xs,y):\n    {statement}")
    assert record["reason"] == reason
    assert not record["findings"]


def test_decision_metadata():
    source = """
def run(xs):
    for x in xs:
        for y in x:
            work(y)
"""
    first, second = _trace(source)
    assert first["reason"] == "reported"
    (finding,) = first["findings"]
    assert finding["kind"] == "PARALLEL"
    assert finding["line"] == 3 and finding["score"] > 0
    assert first["cost"] >= first["trip"] * first["per_iteration"]
    assert not (first["early"] or first["carried"] or first["shared"])
    assert second["reason"] == "outer loop advised"
    assert not second["findings"]


def test_pairwise_resolution():
    source = """
def run(values):
    total = 0
    for x in values:
        for y in values:
            total = total * x + y
    return total
"""
    outer, inner = _trace(source)
    assert outer["reason"] == "pairwise override"
    assert outer["carried"] == 1
    assert [f["kind"] for f in outer["findings"]] == ["PAIRWISE"]
    assert not inner["findings"]


def test_profile_filter():
    profile = advise.Profile.__new__(advise.Profile)
    profile.rows = []
    (record,) = _trace("def f(xs):\n    for x in xs: print(x)", profile)
    assert not record["findings"]
    assert record["reason"] == "unprofiled"
