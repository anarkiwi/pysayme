"""Eligibility boundaries for ordered integer folds."""

import ast
from textwrap import indent

import pytest

from pysayme import Config, vectorize
from tools.lab import fold


def _probe(
    body="acc ^= x", *, seed="acc = 0", params="xs: list[int]", header="x in xs"
):
    tree = ast.parse(
        f"def f({params}):\n"
        + indent(f"{seed}\nfor {header}:\n" + indent(body, "    "), "    ")
    )
    scope = list(vectorize.scopes(tree, Config()))[-1][-1]
    return fold.lower(scope, next(iter(scope.iterations())), "probe")


@pytest.mark.parametrize(
    "params",
    [
        "xs",
        "xs: list[float]",
        "xs: tuple[int,str]",
        "xs: tuple[int]",
        "xs: list[int], int",
        "xs: list[int], list",
        "xs: tuple[bool, ...]",
    ],
)
def test_missing_element_evidence(params):
    assert _probe(params=params) == (None, "unknown integer element type")


@pytest.mark.parametrize(
    "changes, blocker",
    [
        ({"header": "x in range(3)"}, "not direct"),
        ({"header": "x,y in xs"}, "unpacked"),
        ({"seed": "acc = False"}, "integer seed"),
        ({"seed": "acc = 0\nnotify()"}, "integer seed"),
        ({"seed": "xs = unknown\nacc = 0"}, "element type"),
        ({"seed": "acc = 0\nacc = 1"}, "ambiguous"),
        ({"body": "acc ^= x\nif x: break"}, "multiple statements"),
        ({"body": "acc ^= acc & x"}, "no isolated"),
        ({"body": "acc += x"}, "non-bitwise"),
        ({"body": "acc |= f(x)"}, "unsupported element"),
        ({"body": "acc ^= x & True"}, "unsupported element"),
        ({"body": "acc ^= (state >> x) & 1"}, "unsupported bit input"),
        (
            {
                "body": "acc ^= (state >> x) & 1",
                "params": "xs: list[int], state: int",
                "seed": "state = f()\nacc = 0",
            },
            "unsupported bit input",
        ),
    ],
)
def test_exclusions(changes, blocker):
    code, reason = _probe(**changes)
    assert code is None and blocker in reason


def test_outer_word_recurrence():
    source = """def f(xs: tuple[int, ...], word: int, width: int):
    for step in range(10):
        acc = 0
        for x in xs:
            acc ^= (word >> x) & 1
        word = (word >> 1) | (acc << (width - 1))
"""
    scope = list(vectorize.scopes(ast.parse(source), Config()))[-1][-1]
    inner = next(loop for loop in scope.iterations() if loop.target.id == "x")
    code, reason = fold.lower(scope, inner, "probe")
    assert not reason
    assert "cf.assert %valid" in code and "arith.shrsi %word, %count" in code
