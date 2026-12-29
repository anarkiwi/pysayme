"""Structural limits of the separate index arithmetic projection."""

import ast
from textwrap import indent

import pytest

from pysayme import Config, vectorize
from tools.lab import indices, scalar


def _probe(body, params="", prelude=""):
    tree = ast.parse(
        f"{prelude}\ndef f(a, n{params}):\n    for i in range(n):\n"
        + indent(body, "        ")
    )
    scope = list(vectorize.scopes(tree, Config()))[-1][-1]
    loop = next(iter(scope.iterations()))
    terms = indices.terms(scope, loop)
    return scalar.lower(scope, loop, "probe", terms=terms)


def test_index_components():
    code, reason = _probe(
        "a[i + k, 2*i:2*i+width] = a[slice(i, i+width)]\n"
        "if a[i-1]:\n    consume(a[i+2])\nconsume(a[i+3])",
        ", k: int, width",
    )
    assert not reason
    assert code.count("memref.store") == 5
    assert scalar.observe(code) == {"inside": 6, "total": 6}


@pytest.mark.parametrize(
    "body",
    [
        "consume(a[i])",
        "f = lambda: a[i+1]",
        "consume(n and a[i+1])",
        "consume([a[i+1] for i in range(n)])",
        "return a[i+1]",
        "consume(a[slice(i+1)])",
    ],
)
def test_no_unconditional_terms(body):
    with pytest.raises(ValueError, match="no index arithmetic"):
        _probe(body, ", slice")


def test_operand_validation():
    with pytest.raises(ValueError, match="unknown index"):
        _probe("consume(a[i+k])", ", k")
    with pytest.raises(ValueError, match="non-integer"):
        _probe("consume(a[:i+k])", ", k: float")
    assert _probe("k = i\nconsume(a[:i+k])") == (None, "carried scalar")
    assert _probe("consume(a[(i+1)//2])") == (None, "unsupported scalar expression")
