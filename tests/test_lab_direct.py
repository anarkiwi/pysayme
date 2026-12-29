"""Source evidence and body effects on unprojected direct loops."""

import ast
from textwrap import indent

import pytest

from pysayme import Config, vectorize
from tools.lab.direct import describe


def _probe(source="xs", body="pass", before="", params="xs", prelude=""):
    tree = ast.parse(
        f"{prelude}\ndef f({params}):\n"
        + indent(f"{before}\nfor item in {source}:\n" + indent(body, "    "), "    ")
    )
    scope = list(vectorize.scopes(tree, Config()))[-1][-1]
    loop = next(iter(scope.iterations()))
    return describe(scope, loop)


@pytest.mark.parametrize(
    "source, before, kind",
    [
        ("xs", "", "unknown"),
        ("obj.xs", "", "unknown"),
        ("['first']", "", "sequence"),
        ("b'abc'", "", "sequence"),
        ("copies", "pairs = {x: x for x in xs}\ncopies = pairs", "mapping"),
        ("copies", "copies = set(xs)", "set"),
        ("stream", "stream = iter(xs)", "iterator"),
        ("(x for x in xs)", "", "iterator"),
        ("copies", "copies = list(xs)\nif xs:\n    copies = obj", "unknown"),
        ("copies", "copies = obj(xs)", "unknown"),
    ],
)
def test_iterable_origin(source, before, kind):
    assert _probe(source, before=before)["source"] == kind


@pytest.mark.parametrize(
    "prelude, params, kind",
    [
        ("", "xs: list[int]", "sequence"),
        ("import numpy as np", "xs: np.ndarray", "array"),
        ("from collections.abc import Mapping as M", "xs: M", "mapping"),
        ("import typing as t", "xs: t.Iterator[int]", "iterator"),
        ("import custom", "xs: custom.Iterator", "unknown"),
        ("list = unknown", "xs: list", "unknown"),
    ],
)
def test_source_hints(prelude, params, kind):
    data = _probe("alias", before="alias = xs", params=params, prelude=prelude)
    assert data["source"] == kind


@pytest.mark.parametrize("body", ["total += item", "total = total ^ item"])
def test_reduction_evidence(body):
    assert _probe(body=body, before="total = 0")["effects"] == [
        "carried",
        "reduction pattern",
    ]


def test_effects_overlap_without_implying_reduction():
    assert _probe(
        body="total -= item\na[item] = total\nnotify()\nif item:\n    continue",
        before="total = 1",
    )["effects"] == [
        "carried",
        "control",
        "memory write",
        "unresolved call",
    ]
    assert not _probe(body="total = 0\ntotal += item")["effects"]
    assert _probe(body="total += total * item", before="total = 1")["effects"] == [
        "carried"
    ]
