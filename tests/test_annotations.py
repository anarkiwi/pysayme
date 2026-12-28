"""Scalar hint inference through bindings, paths and backedges."""

import ast

from pysayme import Config, vectorize
from pysayme.annotations import infer


def _hints(source):
    tree = ast.parse(source)
    scope = next(sc for name, _, sc in vectorize.scopes(tree, Config()) if name == "f")
    return [
        (node.id, kind)
        for node, kind in sorted(
            infer(scope).items(), key=lambda item: (item[0].lineno, item[0].col_offset)
        )
    ]


def test_direct_parameters():
    source = """
from custom import int
def f(a: int, b: bool, /, c: 'int', *args: float, d: float, **kw: bool):
    return a, b, c, d, args, kw
"""
    assert _hints(source) == [("b", "bool"), ("d", "float")]


def test_aliases_survive_rebinding():
    source = """
def f(n: int, other):
    a = b = n
    n = other
    c: object = a
    return (d := c), n, d, b
"""
    assert _hints(source) == [(name, "int") for name in ("n", "a", "c", "d", "b")]


def test_join_requires_agreement_and_binding():
    source = """
def f(a: int, b: int, c: float, flag):
    if flag:
        x = y = z = a
    else:
        y = b
        z = c
    return x, y, z
"""
    assert _hints(source) == [("a", "int"), ("b", "int"), ("c", "float"), ("y", "int")]


def test_cyclic_copies_and_zero_trip():
    source = """
def f(n: int, items):
    x = n
    for item in items:
        y = x
        x = y
    return x, y
"""
    assert _hints(source) == [(name, "int") for name in ("n", "x", "y", "x")]


def test_unknown_backedge_and_comprehension_shadowing():
    source = """
def f(n: int, items):
    xs = [n for n in items]
    for item in items:
        y = n
        n += item
    return n, y
"""
    assert not _hints(source)


def test_incomplete_or_unreachable():
    assert not _hints("def f(n: int): yield n")
    assert not _hints("def f(n: int):\n    return\n    use(n)")
    assert not _hints("def f(n): return n")


def test_hidden_copy_and_unbound_alias():
    source = """
def f(n: int, items):
    copies = [(last := n) for n in items]
    if items:
        alias = n
    obj.value = forwarded = alias
    return last, forwarded
"""
    assert _hints(source) == [("n", "int")]
    assert not _hints("from custom import *\ndef f(n: int): return n")
    assert not _hints("int = Custom\ndef f(n: int): return n")
