"""Eligibility boundaries for ordered integer folds."""

import ast
from textwrap import indent

import pytest

from pysayme import Config, vectorize
from tools.lab import fold


def _probe(
    body="acc ^= x",
    *,
    seed="acc = 0",
    params="xs: list[int]",
    header="x in xs",
    after="",
):
    tree = ast.parse(
        f"def f({params}):\n"
        + indent(
            f"{seed}\nfor {header}:\n" + indent(body, "    ") + "\n" + after, "    "
        )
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


@pytest.mark.parametrize(
    "body, expression",
    [
        ("copy = x\nacc ^= copy", "x"),
        ("unused = x\nacc ^= x", "x"),
        ("copy = x\nmask = 13\nterm = copy & mask\nacc ^= term", "x & 13"),
        ("term = x\nterm = term | 2\nacc ^= term", "x | 2"),
        ("mask = 3\nterm = x & mask\nmask = 5\nacc ^= term", "x & 3"),
    ],
)
def test_temporaries_preserve_reaching_values(body, expression):
    code, reason = _probe(body)
    assert code, reason
    direct, _ = _probe(f"acc ^= {expression}")
    assert code == direct


@pytest.mark.parametrize(
    "body",
    [
        "temp = read(x)\nacc ^= temp",
        "unused = read(x)\nacc ^= x",
        "acc ^= x\nnotify(x)",
        "acc ^= x\nif x: break",
        "if x: continue\nacc ^= x",
        "for y in xs: acc ^= y\nacc ^= x",
        "tmp = x + 1\nacc ^= tmp",
        "unused = 1 // x\nacc ^= x",
        "xs[0] = x\nacc ^= x",
        "x = x & 7\nacc ^= x",
        "acc ^= x\nacc &= 3",
        "tmp = acc\nacc ^= tmp",
        "acc ^= x\ntmp = acc",
        "tmp = prior\nprior = x\nacc ^= tmp",
    ],
)
def test_slice_does_not_hide_unsafe_statements(body):
    code, reason = _probe(body)
    assert code is None and reason


def test_slice_excludes_live_temporary():
    code, reason = _probe("tmp = x\nacc ^= tmp", after="return acc, tmp")
    assert code is None and reason


def test_slice_excludes_shared_temporary():
    code, reason = _probe("tmp = x\nacc ^= tmp", seed="global tmp\nacc = 0")
    assert code is None and reason


def _slices(body):
    source = "def f(xs: list[int]):\n    acc = 0\n    for x in xs:\n" + indent(
        body, "        "
    )
    tree = ast.parse(source)
    scope = list(vectorize.scopes(tree, Config()))[-1][-1]
    loop = next(iter(scope.iterations()))
    for stmt in loop.body:
        stmt.op_id = stmt.lineno
    before = ast.dump(loop)
    record = {}
    fold.lower(scope, loop, "probe", record=record)
    assert ast.dump(loop) == before
    return record["slices"]


def test_reaching_edges_ignore_overwritten_and_unrelated_values():
    (record,) = _slices("unused = x\nmask = 7\nterm = x & mask\nmask = 3\nacc ^= term")
    assert record == {
        "statements": [5, 6, 8],
        "update": 8,
        "edges": [[6, 5], [8, 6]],
        "barriers": [],
    }


def test_calls_across_slice_boundary():
    (record,) = _slices("tmp = read(x)\nobserve(tmp)\nacc ^= tmp")
    assert record["edges"] == [[6, 4]]
    assert record["barriers"] == ["call in slice", "call outside slice"]


def test_cyclic_updates_have_distinct_roots():
    records = _slices("acc ^= x\nacc &= 3")
    assert [r["update"] for r in records] == [4, 5]
    for record in records:
        assert record["edges"] == [[4, 5], [5, 4]]
        assert "multiple reductions" in record["barriers"]
