"""Exercise rejected projections through real lowering before diagnosis."""

import ast
from textwrap import indent

import pytest

from pysayme import Config, vectorize
from tools.lab import requirements
from tools.lab.projections import _lower


def _diagnose(task, body, header="i in range(n)", params="k", before=""):
    tree = ast.parse(
        f"def f(a, b, n, {params}):\n"
        + indent(f"{before}\nfor {header}:\n" + indent(body, "    "), "    ")
    )
    scope = list(vectorize.scopes(tree, Config()))[-1][-1]
    loop = next(iter(scope.iterations()))
    for number, node in enumerate(ast.walk(loop)):
        node.op_id = number
    _, reason = _lower(scope, loop, "probe", {"task": task})
    return requirements.analyze(scope, loop, task, reason)


def test_independent_requirements_and_ablation():
    body = "a[i] = (i + k) // 2"
    assert _diagnose("scalar", body, "i in range(n-1)") == (
        {"symbolic range stop", "integer floor division", "integer operand evidence"},
        set(),
    )
    assert _diagnose("scalar", body, params="k: int") == (
        {"integer floor division"},
        set(),
    )
    assert _diagnose("scalar", "a[i] = i + k", params="k: int") == (set(), set())


def test_scalar_bindings_and_literals():
    body = "x = i + unit\na[i] = (x % 4) & 1"
    assert _diagnose("scalar", body, before="unit = 3") == (
        {"integer remainder", "integer bitwise operations"},
        set(),
    )
    needs, hard = _diagnose("scalar", "a[i] = i // k\nx = x + i\nconsume(x)")
    assert needs == {"integer floor division", "integer operand evidence"}
    assert hard == {
        "unproved positive divisor",
        "carried scalar",
        "unsupported scalar statement (Expr)",
    }


def test_enumeration_index_only():
    header = "i, item in enumerate(a)"
    assert _diagnose("index", "consume(b[i + k], a[i:i+width])", header) == (
        {"enumerate induction", "integer operand evidence"},
        set(),
    )
    assert _diagnose("index", "consume(b[i + item])", header)[1] == {"carried scalar"}
    assert _diagnose("scalar", "b[i] = i", header)[1] == {
        "unsupported iterator enumerate"
    }


def test_affine_checks_after_bound():
    header = "i in range(len(a) - 1)"
    assert _diagnose("affine", "a[i] = a[i + 1]", header) == (
        {"symbolic range stop"},
        set(),
    )
    needs, hard = _diagnose("affine", "a[i] = b[i * i]\na[i - 1] = 2\nb = k", header)
    assert needs == {"symbolic range stop"}
    assert hard == {
        "unresolved alias",
        "non-affine index",
        "negative or oversized index",
        "rebound base or index",
    }


@pytest.mark.parametrize(
    "task, body, header, reason",
    [
        ("index", "consume(a[i + k])", "i in range(n)", "non-integer operand"),
        ("index", "consume(a[i + 1])", "i in range(0,n,0)", "zero step"),
        ("index", "consume(a[i])", "i in range(n)", "no index arithmetic in prefix"),
        ("scalar", "x = i - True", "i in range(n)", "non-index literal"),
        ("scalar", "i = i + 1", "i in range(n)", "rebound induction"),
        ("scalar", "x = i / 3", "i in range(n)", "unsupported operator Div"),
        ("scalar", "x = a[i]", "i in range(n)", "unsupported expression Subscript"),
        ("scalar", "x = i", "i in range(1)", "short range"),
        ("affine", "b.attr[i] = 0", "i in range(n)", "indirect base"),
        ("affine", "consume(i)", "i in range(n)", "unsupported statement"),
        ("affine", "a[i] = 2", "i in range(f(n))", "nonconstant or invalid bound"),
    ],
)
def test_hard_barriers(task, body, header, reason):
    _, barriers = _diagnose(task, body, header, "k: float")
    assert reason in barriers
