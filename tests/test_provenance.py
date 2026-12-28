"""Dependency ordering, convergence and separation of advisory facts."""

import ast

from pysayme import Config, vectorize
from pysayme.vecexpr import ARRAY, ELEM


def _scope(source):
    return list(vectorize.scopes(ast.parse(source), Config()))[-1][2]


def test_long_chains():
    chain = "".join(f"x{i} = x{i+1}\n" for i in range(1500))
    scope = _scope("import numpy as np\n" + chain + "x1500 = np.arange(4)")
    assert scope.env["x0"] == ARRAY
    assert "x0" in scope.num
    assert "x1500" in scope.small


def test_recursive_groups():
    source = """
def f(x: np.ndarray):
    a = b
    b = a
    c = x + d
    d = c
    e = x[f]
    f = e + x
    g = e
    h = x
    h = 1
    h += 1
"""
    scope = _scope(source)
    assert scope.env == dict.fromkeys(("c", "d", "x", "f"), ARRAY)


def test_loop_bindings():
    source = """
def f(x: np.ndarray, n: int):
    length = len(x)
    for i, value in enumerate(x):
        out = value
    for j in range(length):
        use(n)
"""
    scope = _scope(source)
    assert scope.env == {"x": ARRAY, "value": ELEM, "out": ELEM}
    assert scope.counted("length")
    assert list(scope.scalar_hints().values()) == ["int"]
    assert "n" not in scope.num
    assert scope.scalar_hints() is scope.scalar_hints()
    first, second = scope.iterations()
    assert scope.effects(first).dependency == "independent"
    assert scope.effects(second).dependency == "unknown"
    assert scope.effects(first) is scope.effects(first)
