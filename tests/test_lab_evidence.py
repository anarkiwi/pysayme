"""Check evidence on the same replayed occurrences as the lab."""

import ast

import pytest

from tools.lab import evidence, facts


def _results(source):
    tree = facts.replay(
        row for table, row in facts.rows("p", source) if table == "operations"
    )
    results = evidence.analyze(tree)
    expressions = [node for node in ast.walk(tree) if isinstance(node, ast.expr)]
    assert set(results) == {node.op_id for node in expressions}
    return {
        (ast.unparse(node), type(getattr(node, "ctx", None))): results[node.op_id]
        for node in expressions
    }


def test_dispatch():
    source = """
def f(x: int, y):
    a = x
    y.attr = a + 1
    y[0] = y.attr
    return x is y, y[2], y + 1, y(), 1 / 2, 1j * 3, 2 ** 3

del y[1]
del a
"""
    results = _results(source)
    assert results["a", ast.Store] == ("dynamic", "write")
    assert results["a", ast.Load] == ("int", "read")
    assert results["a", ast.Del] == ("dynamic", "delete")
    assert results["a + 1", type(None)] == ("int", "unknown")
    for key in (
        ("y.attr", ast.Store),
        ("y.attr", ast.Load),
        ("y[0]", ast.Store),
        ("y[1]", ast.Del),
        ("y[2]", ast.Load),
        ("y + 1", type(None)),
        ("y()", type(None)),
        ("2 ** 3", type(None)),
    ):
        assert results[key] == ("dynamic", "unknown")
    assert results["x is y", type(None)] == ("bool", "pure")
    assert results["1 / 2", type(None)] == ("float", "pure")
    assert results["1j * 3", type(None)] == ("complex", "pure")


def test_provenance():
    source = """
import numpy as np
def f(x: np.ndarray):
    a = np.zeros(5)
    b = [1, 2]
    c = 4
    d = len(b)
    return a, b, c, d, x, None
"""
    results = _results(source)
    for name, kind in zip(
        "abcdx", ("array", "sequence", "int", "int", "array"), strict=True
    ):
        assert results[name, ast.Load] == (kind, "read")
    assert results["len(b)", type(None)] == ("int", "unknown")
    assert results["None", type(None)] == ("none", "pure")


@pytest.mark.parametrize(
    "source,calls",
    [
        (
            """
import numpy as np
len = other
def f(np, int):
    return np.zeros(5), len(z), int(z), obj.x.y(), factory()()
""",
            ("np.zeros(5)", "len(z)", "int(z)", "obj.x.y()", "factory()()"),
        ),
        (
            """
import numpy as np
def f():
    from .module import len
    return len(z), np.ones(4)
def g():
    import other as np
    def inner():
        return np.zeros(3)
""",
            ("len(z)", "np.ones(4)", "np.zeros(3)"),
        ),
    ],
)
def test_shadowing(source, calls):
    results = _results(source)
    for call in calls:
        assert results[call, type(None)] == ("dynamic", "unknown")


def test_containers():
    source = """
a, b = z
([], [*xs], {}, {x:1}, {1}, {x}, [i for i in xs],
 {i for i in xs}, {i: i for i in xs}, f'{x}', not x)
"""
    results = _results(source)
    for value, kind in (("[]", "sequence"), ("{}", "mapping"), ("{1}", "set")):
        assert results[value, ast.Load if value == "[]" else type(None)] == (
            kind,
            "allocate",
        )
    for (name, _), (_, effect) in results.items():
        if name in {"[*xs]", "{x: 1}", "{x}", "not x"} or (
            " for " in name and not name.startswith("(")
        ):
            assert effect == "unknown"
