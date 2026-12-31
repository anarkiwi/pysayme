"""Production advisor decisions on the original analyzer's syntax nodes."""

import ast
import sys
import json

import pytest
from conftest import launch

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
    source = """
def show(extra):
    for key in {'x': 1, **extra}: print(key)
    d = {}
    d.update(extra)
    for key in d: print(key)
"""
    records = _trace(source)
    assert [r["trip"] for r in records] == [advise.UNKNOWN_TRIP] * 2


def _measured(tmp_path, body, invocations=40):
    source = """
def work(x):
    return sum(i for i in range(x))

def run(xs):
"""
    source += body
    module = tmp_path / "audit.py"
    module.write_text(
        source + f"\nfor _ in range({invocations}): run(range(4))\n", encoding="utf-8"
    )
    path = tmp_path / "out.prof"
    launch([sys.executable, "-m", "cProfile", "-o", path, module], check=True)
    return _trace(source), _trace(source, advise.Profile(path))


def test_short_measured_loops_suppress_pool_advice(tmp_path):
    static, measured = _measured(
        tmp_path,
        """
    for x in xs:
        work(x)
    for x in xs[::2]:
        print(x)
""",
    )
    assert [r["findings"][0]["kind"] for r in static] == ["PARALLEL", "CONCURRENT"]
    assert [r["trip"] for r in measured] == [4, 2]
    assert all(r["reason"] == "below minimum trip count" for r in measured)


@pytest.mark.parametrize(
    "body",
    [
        "    for x in xs:\n        if x: work(x)",
        "    for x in xs:\n        x and work(x)",
        "    for x in xs:\n        if x: continue\n        work(x)",
        "    for x in xs:\n        work(x)\n    work(1)",
        "    other = work\n    for x in xs: work(x)\n    other(1)",
        "    for x in xs:\n        for y in xs: work(y)",
        "    if xs:\n        for x in xs: work(x)",
    ],
)
def test_non_unique_or_conditional_counts_are_not_trips(tmp_path, body):
    _, measured = _measured(tmp_path, body)
    assert all(r["trip"] == advise.UNKNOWN_TRIP for r in measured)


@pytest.mark.parametrize(
    "body, invocations",
    [
        ("    if not xs: return\n    for x in xs: work(x)", 1),
        (
            "    for x in xs:\n        def helper(n=x): return work(n)\n        work(x)",
            40,
        ),
    ],
    ids=["early-return", "nested-definition"],
)
def test_short_loop_with_unconditional_call(tmp_path, body, invocations):
    static, measured = _measured(tmp_path, body, invocations)
    assert static[0]["findings"][0]["kind"] == "PARALLEL"
    assert measured[0]["trip"] == 4
    assert measured[0]["reason"] == "below minimum trip count"


@pytest.mark.parametrize(
    "witness, expected", [("", advise.UNKNOWN_TRIP), ("print(x)", 4)]
)
def test_nested_while_condition_cannot_count_outer_iterations(
    tmp_path, witness, expected
):
    _, measured = _measured(
        tmp_path,
        f"""
    for x in xs:
        {witness}
        while work(x):
            x -= 1
""",
    )
    outer, inner = measured
    assert outer["trip"] == expected
    assert inner["trip"] == advise.UNKNOWN_TRIP


def test_nested_defaults_can_share_the_counted_call(tmp_path):
    _, measured = _measured(
        tmp_path,
        """
    for x in xs:
        def helper(n=work(x)):
            return n
        work(x)
""",
    )
    assert measured[0]["trip"] == advise.UNKNOWN_TRIP


def test_nested_counts_use_immediate_parent_total(tmp_path):
    _, measured = _measured(
        tmp_path,
        """
    for x in xs[:2]:
        print(x)
        for y in range(len(xs) + 1):
            work(y)
            for z in xs[:y]:
                abs(z)
""",
    )
    assert [r["trip"] for r in measured] == [2, 5, 2]
    assert all(r["reason"] == "below minimum trip count" for r in measured)


def test_conditional_inner_loop_has_unknown_entries(tmp_path):
    _, measured = _measured(
        tmp_path,
        """
    for x in xs:
        print(x)
        if x:
            for y in xs: work(y)
""",
    )
    assert [r["trip"] for r in measured] == [4, advise.UNKNOWN_TRIP]


@pytest.mark.parametrize(
    "body",
    [
        "    with nullcontext(xs) as values:\n        for x in values: work(x)",
        "    for x in xs:\n        with nullcontext(x) as value: work(value)",
    ],
)
def test_profile_trips_through_with(tmp_path, body):
    _, measured = _measured(tmp_path, "    from contextlib import nullcontext\n" + body)
    assert measured[0]["trip"] == 4
    assert measured[0]["reason"] == "below minimum trip count"


def test_with_does_not_make_a_conditional_call_unconditional(tmp_path):
    _, measured = _measured(
        tmp_path,
        """
    from contextlib import nullcontext
    for x in xs:
        with nullcontext():
            if x: work(x)
""",
    )
    assert measured[0]["trip"] == advise.UNKNOWN_TRIP
