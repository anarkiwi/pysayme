"""Loop-local binding evidence for partial computation chains."""

import ast
from textwrap import indent

import pytest

from pysayme import Config, vectorize
from tools.lab import evidence, facts, partial


def _candidates(source, index=0):
    tree = facts.replay(
        row for table, row in facts.rows("module", source) if table == "operations"
    )
    links = {}
    hints = evidence.analyze(tree, links)
    results = {
        node: hints[node.op_id] for node in ast.walk(tree) if isinstance(node, ast.expr)
    }
    expressions = {node.op_id: ast.unparse(node) for node in results}
    scope = next(s for name, _, s in vectorize.scopes(tree, Config()) if name == "run")
    loop = list(scope.iterations())[index]
    report = partial.analyze(scope, loop, results, links)
    return {
        expressions[item["root"]]: (
            [expressions[op] for op in item["dependencies"]],
            item["barriers"],
        )
        for item in report["candidates"]
    }


def test_transitive_bindings():
    source = """
def run(xs, scale: int):
    for x in xs:
        first = scale + 1
        emit(x)
        second = first * 2
        consume(second - 3)
"""
    dependencies, barriers = _candidates(source)["second - 3"]
    assert {"scale", "scale + 1", "first", "first * 2", "second"} <= set(dependencies)
    assert {"x", "emit(x)", "second - 3"}.isdisjoint(dependencies)
    assert barriers


@pytest.mark.parametrize(
    "body, excluded",
    [
        ("consume(x + 1)", "x + 1"),
        ("step = x\nconsume(step + 1)", "step + 1"),
        ("consume(n + 1)\nn = n + 2", "n + 1"),
        ("if x:\n    n = 2\nelse:\n    n = 3\nconsume(n + 1)", "n + 1"),
        ("break\nconsume(n + 1)", "n + 1"),
        ("if x:\n    consume(n + 1)\n    break", "n + 1"),
    ],
)
def test_no_repeating_chain(body, excluded):
    source = "def run(xs, n):\n    for x in xs:\n" + indent(body, " " * 8)
    assert excluded not in _candidates(source)


def test_loop_boundaries():
    source = """
def run(n):
    for x in range(n + 1):
        for y in range(x):
            consume(n + 2)
    else:
        consume(n + 3)
"""
    outer = _candidates(source)
    assert {"n + 1", "range(n + 1)", "n + 2", "n + 3"}.isdisjoint(outer)
    assert "n + 2" in _candidates(source, 1)


def test_header_and_protocol_dispatch():
    source = """
def run(xs, i):
    while i < len(xs):
        consume(float('4'), xs[i])
        i += 1
"""
    candidates = _candidates(source)
    assert candidates["len(xs)"][1]
    assert not candidates["float('4')"][1]


def test_nested_control_and_allocations():
    source = """
import numpy as np
def run(xs,n):
    for x in xs:
        if x:
            consume(np.zeros((n,2)), -n + 1)
        ignore([n+2 for i in xs])
        print(4+5)
"""
    cases = _candidates(source)
    assert set(cases) == {"np.zeros((n, 2))", "-n + 1"}
    assert "allocation identity" in cases["np.zeros((n, 2))"][1]
    assert "protocol.array" in cases["np.zeros((n, 2))"][1]


def test_minimal_barriers():
    def row(eligible, *groups):
        return {
            "eligible": eligible,
            "partial": {
                "status": "analyzed",
                "candidates": [{"barriers": g, "conditional": False} for g in groups],
            },
        }

    study = partial.summarize(
        [
            row([], ["x"], ["x", "y"], ["z"], ["x"]),
            row([], ["x"], []),
            row(["scalar"], ["z"]),
            row([], ["z"]),
        ]
    )
    assert study["needs"] == [
        {"barriers": ["z"], "loops": 2},
        {"barriers": ["x"], "loops": 1},
    ]
    assert study["counts"]["classified_outside"] == 1
