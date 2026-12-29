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


@pytest.mark.parametrize(
    "setup, iterable, statement, reason",
    [
        ("total = 0", "xs", "total += work(y)", "loop-carried dependence"),
        ("fn = lambda y: y", "xs", "total += fn(y)", "loop-carried dependence"),
        ("out = {}", "xs", "out[x] = work(y)", "shared write"),
        ("out = []", "iter(out)", "out.append(work(y))", "reused collection output"),
    ],
)
def test_parallel_blocker(setup, iterable, statement, reason):
    source = f"""
def f(xs, total):
    {setup}
    for x in {iterable}:
        for y in x:
            {statement}
"""
    outer, _ = _trace(source)
    assert outer["parallel_check"] == outer["reason"] == reason
    assert not outer["findings"]


@pytest.mark.parametrize(
    "call,kind", [("work(y)", "PARALLEL"), ("requests.get(y)", "CONCURRENT")]
)
def test_ordered_collection(call, kind):
    source = f"""
import requests
def f(xs):
    out = []
    for x in xs:
        for y in x:
            out.append({call})
    return out
"""
    finding = next(
        a for a in advise.scan(source, "audit.py", Config()) if a.kind == kind
    )
    assert "private results" in finding.action
    assert "merge in input order" in finding.action
    assert "no shared writes" not in finding.why


@pytest.mark.parametrize("view", ["", ".items()", ".keys()", ".values()"])
def test_small_formatting_dictionary(view):
    (record,) = _trace(
        "def show(x):\n"
        "    fields = {'x': x, 'y': 2}\n"
        f"    for field in fields{view}: print(f'{{field}}')\n"
    )
    assert record["trip"] == 2 and not record["findings"]


def test_dictionary_expansion_or_intervening_mutation_is_unknown():
    records = _trace("""
def show(extra):
    for key in {'x': 1, **extra}: print(key)
    d = {}
    d.update(extra)
    for key in d: print(key)
""")
    assert [r["trip"] for r in records] == [advise.UNKNOWN_TRIP] * 2
