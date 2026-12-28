"""Source-preserving iteration descriptions and scoped builtin recognition."""

import ast

import pytest

from pysayme import Config, vectorize
from pysayme.iteration import describe


def _describe(source):
    tree = ast.parse(source)
    scope = list(vectorize.scopes(tree, Config()))[-1][2]
    return describe(scope.body[-1], scope)


@pytest.mark.parametrize(
    "source,kind,inputs,start,stop,step",
    [
        ("range(n)", "range", (), None, "n", None),
        ("range(lo, n)", "range", (), "lo", "n", None),
        ("range(n, 0, -2)", "range", (), "n", "0", "-2"),
        ("enumerate(xs)", "enumerate", ("xs",), None, None, None),
        ("enumerate(xs, i)", "enumerate", ("xs",), "i", None, None),
        ("enumerate(xs, start=8)", "enumerate", ("xs",), "8", None, None),
        ("enumerate(iterable=xs)", "enumerate", ("xs",), None, None, None),
        ("sorted(xs, key=f, reverse=True)", "sorted", ("xs",), None, None, None),
        ("reversed(xs)", "reversed", ("xs",), None, None, None),
        ("rows.items()", "items", ("rows",), None, None, None),
        ("xs", "direct", ("xs",), None, None, None),
        ("obj.data[1:]", "direct", ("obj.data[1:]",), None, None, None),
    ],
)
def test_inputs(source, kind, inputs, start, stop, step):
    loop = _describe(f"for value in {source}: pass")
    assert loop.kind == kind
    assert tuple(map(ast.unparse, loop.inputs)) == inputs
    bounds = loop.start, loop.stop, loop.step
    assert tuple(ast.unparse(b) if b else None for b in bounds) == (start, stop, step)


def test_unpacking_and_dynamic_strictness():
    loop = _describe(
        "for [a, (b, *tail), c, obj.key, out[j]] in zip(xs, ys, strict=check): pass"
    )
    assert loop.kind == "zip"
    assert loop.targets == ("a", "b", "tail", "c")
    assert loop.inputs == tuple(loop.node.iter.args)
    assert loop.strict is loop.node.iter.keywords[0].value
    assert isinstance(loop.node.target, ast.List)


def test_predicate():
    loop = _describe("while ready(): pass")
    assert loop.kind == "predicate"
    assert not loop.targets
    assert loop.inputs == (loop.node.test,)


@pytest.mark.parametrize(
    "source",
    [
        "def f(*range):\n    for x in range(2): pass",
        "def f(range):\n    for x in range(2): pass",
        "def f():\n    global zip\n    for x in zip(xs, ys): pass",
        "import range\nfor x in range(2): pass",
        "from m import *\nfor x in range(2): pass",
        "from m import seq as range\nfor x in range(2): pass",
        "for x in obj.zip(xs, ys): pass",
        "for x in factory()(): pass",
        "for x in zip(*arrays): pass",
        "for x in zip(xs, **kw): pass",
        "for x in enumerate(xs, 0, start=4): pass",
        "for x in range(1, 2, 3, 4): pass",
    ],
)
def test_opaque(source):
    loop = _describe(source)
    assert loop.kind == "opaque"
    assert loop.inputs == (loop.node.iter,)


def test_builtin_aliases():
    assert _describe("import builtins as b\nfor x in b.range(3): pass").kind == "range"
    assert (
        _describe("from builtins import zip as z\nfor x in z(a, b): pass").kind == "zip"
    )
