"""Scope isolation, lazy dependencies and recursive cost analysis."""

import ast

import pytest

from pysayme import Config, vectorize
from pysayme.advise import _Advisor
from pysayme.passes import PassManager, analysis


class Dependencies:
    """A dependency chain with a switchable back edge."""

    def __init__(self):
        self.passes = PassManager()
        self.cycle = True

    @analysis
    def first(self):
        return self.second()

    @analysis
    def second(self):
        if self.cycle:
            return self.first()
        return None


def test_cycle_does_not_poison_results():
    deps = Dependencies()
    with pytest.raises(RuntimeError, match="Cyclic.*first"):
        deps.first()
    deps.cycle = False
    assert deps.first() is None
    assert deps.second() is None
    assert deps.passes.stats()["second"][:2] == (2, 1)


def test_scope_nodes_and_cost_reuse():
    source = """
def outer(xs):
    for i in range(10):
        for j in range(20):
            xs[i] += j
    def inner():
        return 1
"""
    tree = ast.parse(source)
    scopes = {name: (fn, sc) for name, fn, sc in vectorize.scopes(tree, Config())}
    fn, scope = scopes["outer"]
    inner, nested = scopes["outer.inner"]
    advisor = _Advisor(scope, "a.py", "outer", {"fns": {}, "defs": {}})
    assert "findings" not in scope.passes.stats()
    assert inner.body[0] not in scope.nodes()
    assert inner.body[0] in nested.nodes()
    assert scope.passes.stats()["nodes"][0] == 1
    loop = fn.body[0]
    total = advisor.stmt_cost(loop)
    assert total > advisor.stmt_cost(loop.body[0]) > 0
    assert advisor.passes.stats()["stmt_cost"][:2] == (3, 1)
