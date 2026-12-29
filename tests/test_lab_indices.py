"""Structural limits of the separate index arithmetic projection."""

import ast
import os
import re
from textwrap import indent

import pytest

from pysayme import Config, vectorize
from tools.lab import indices, pipeline, scalar


def _probe(
    body,
    params="",
    prelude="",
    header="i in range(n)",
    *,
    enumeration=True,
    remainder=True,
):
    tree = ast.parse(
        f"{prelude}\ndef f(a, n{params}):\n    for {header}:\n"
        + indent(body, "        ")
    )
    scope = list(vectorize.scopes(tree, Config()))[-1][-1]
    loop = next(iter(scope.iterations()))
    terms = indices.terms(scope, loop, enumeration=enumeration)
    return scalar.lower(scope, loop, "probe", terms=terms, remainder=remainder)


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


def test_enumerated_counter():
    header = "i, item in enumerate(a, start=-3)"
    code, reason = _probe("consume(a[(i-1)%4], item)", header=header)
    assert not reason
    assert scalar.observe(code) == {"inside": 4, "total": 4}
    assert _probe("consume(a[i:i+item])", header=header) == (None, "carried scalar")
    assert _probe("i = 3\nconsume(a[i+1])", header=header) == (
        None,
        "rebound induction",
    )
    with pytest.raises(ValueError, match="not scalar range"):
        _probe("consume(a[i+1])", header=header, enumeration=False)
    assert _probe("consume(a[i%4])", remainder=False) == (
        None,
        "unsupported scalar expression",
    )


@pytest.mark.parametrize(
    "header, params, prelude",
    [
        ("i, item in enumerate(a)", ", enumerate", ""),
        ("i, item in enumerate(a)", "", "enumerate = custom"),
        ("i, i in enumerate(a)", "", ""),
        ("i, (x, y) in enumerate(a)", "", ""),
        ("i, *items in enumerate(a)", "", ""),
    ],
)
def test_invalid_enumeration(header, params, prelude):
    with pytest.raises(ValueError, match="ambiguous enumeration|not scalar range"):
        _probe("consume(a[i+1])", params, prelude, header)


@pytest.mark.parametrize(
    "divisor", ["0", "-3", "True", "2.0", "k", "i+1", str(1 << 63)]
)
def test_invalid_divisor(divisor):
    code, reason = _probe(f"consume(a[i % ({divisor})])", ", k: int")
    assert code is None and reason in {"unproved positive divisor", "non-index literal"}


@pytest.mark.parametrize(
    "header,reason",
    [
        ("i in range(n)", "unsupported scalar expression"),
        ("i, item in enumerate(a)", "not scalar range"),
    ],
)
def test_extensions_are_index_only(header, reason):
    source = f"def f(a, n):\n    for {header}:\n        a[i] = i % 4"
    scope = list(vectorize.scopes(ast.parse(source), Config()))[-1][-1]
    loop = next(iter(scope.iterations()))
    assert scalar.lower(scope, loop, "probe") == (None, reason)


def test_negative_dividend_folds_like_python():
    opt = os.getenv("LAB_OPT")
    if not opt:
        pytest.skip("MLIR lab integration")
    code, reason = _probe("consume(a[(0*i-9)%4])")
    assert not reason
    outputs, _ = pipeline.run("index", {"probe": code}, ["canonicalize"], opt)
    result = outputs["probe"]
    name = re.search(r"memref.store (%\w+),", result).group(1)
    assert f"{name} = arith.constant {(-9)%4} : index" in result
