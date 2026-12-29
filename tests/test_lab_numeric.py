"""Evidence for successful builtin arithmetic and uncertain dispatch."""

import ast

import pytest

from tools.lab import evidence, facts


def _result(source):
    tree = facts.replay(
        row for table, row in facts.rows("module", source) if table == "operations"
    )
    hints = evidence.analyze(tree)
    return {
        ast.unparse(n): hints[n.op_id]
        for n in ast.walk(tree)
        if isinstance(n, (ast.BinOp, ast.UnaryOp, ast.Call))
    }


@pytest.mark.parametrize(
    "expression,kind",
    [
        ("True & False", "bool"),
        ("False | 2", "int"),
        ("3 << 1", "int"),
        ("9 // 4", "int"),
        ("9 % 4.5", "float"),
        ("7 / 3", "float"),
        ("1j * 3", "complex"),
        ("+True", "int"),
        ("-2.5", "float"),
        ("~3", "int"),
        ("1.0 << 2", None),
        ("3j // 1", None),
        ("2 ** 4", None),
        ("'a' + 'b'", None),
    ],
)
def test_builtin_dispatch(expression, kind):
    result = _result(expression)
    (value,) = result.values()
    assert value == ((kind, "pure") if kind else ("dynamic", "unknown"))


def test_copy_and_conversion():
    source = """
def f(x):
    n=int(x)
    m=n
    offset=-m+2
    ratio=float(x)
    return (offset << 1) / ratio, len(x) + 1
"""
    result = _result(source)
    assert result["int(x)"] == result["len(x)"] == ("int", "unknown")
    assert result["float(x)"] == ("float", "unknown")
    assert result["len(x) + 1"] == ("int", "pure")
    assert result["offset << 1"] == ("int", "pure")
    assert result["(offset << 1) / ratio"] == ("float", "pure")


@pytest.mark.parametrize(
    "source",
    [
        "def f(x: int): return x+1",
        "def f(int, obj):\n    x=int(obj)\n    return x+1",
        "def f(flag):\n    if flag: x=1\n    return x+1",
        "def f(flag):\n    x=1\n    if flag: x=custom()\n    return x+1",
        "def f():\n    global x\n    x=1\n    return x+1",
        "def g() -> int: return custom()\ndef f():\n    x=g()\n    return x+1",
        "def f(xs):\n    x=0\n    for y in xs:\n        use(x+1)\n        x=y",
    ],
)
def test_unproven_operand(source):
    assert _result(source)["x + 1"][1] == "unknown"


def test_candidate_checks():
    source = """
def f(values, scale: float, obj):
    width = int(obj)
    for value in values:
        consume(value, (scale + width) * 2, width + 1)
"""
    tree = facts.replay(
        row for table, row in facts.rows("module", source) if table == "operations"
    )
    studies = {}
    evidence.snapshot([("module", "f.py", tree)], studies)
    (study,) = studies["module"].values()
    cases = study["candidates"]
    load = next(
        n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "scale"
    )
    assert [c["checks"] for c in cases] == [
        [[load.op_id, "float"]],
        [[load.op_id, "float"]],
        [],
    ]
    assert [c["barriers"] for c in cases] == [
        ["dispatch BinOp"],
        ["dispatch BinOp"],
        [],
    ]
