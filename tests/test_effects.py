"""Explicit loop dependencies across branches, backedges and nested loops."""

import ast

import pytest

from pysayme.controlflow import FlowScope
from pysayme.effects import summarize


def _effects(source, index=0):
    scope = FlowScope({"rng": "numpy.random"}, [], ast.parse(source).body)
    return summarize(scope, tuple(scope.iterations())[index])


def test_loop_boundary():
    source = """
for i in make(items):
    tmp = i + offset
    output = tmp
    if False:
        unreachable = before
else:
    log(output)
"""
    result = _effects(source)
    assert result.dependency == "independent"
    assert result.reads == {"i", "offset", "tmp"}
    assert result.writes == {"i", "tmp", "output"}
    assert not result.calls
    assert result.may_raise


def test_branches_and_early_exit():
    source = """
while n:
    if skip:
        n -= 1
        continue
    if stop:
        final = n
        break
    if test:
        tmp = n
    n = tmp + final
"""
    result = _effects(source)
    assert result.carried == {"tmp", "n"}
    assert result.dependency == "carried"
    assert result.mutations == {"n"}
    assert result.control == {"Continue", "Break"}


def test_nested_reentry():
    source = """
for outer in items:
    for i in group:
        y = x
        x = i
        break
"""
    assert _effects(source).carried == {"x"}
    assert not _effects(source, 1).carried


def test_while_predicate_and_else():
    source = """
while (value := advance(value)):
    pass
else:
    raise Oops()
"""
    result = _effects(source)
    assert result.calls == {"advance"}
    assert result.carried == {"value"}
    assert not result.control


def test_memory_roots_and_calls():
    source = """
for i in indices:
    obj.buffer[i] += other[i]
    obj.count = counter
    values.append(obj)
    factory().cache[i] = methods[i](data=buf)
    rng.sample()
"""
    result = _effects(source)
    assert result.item_reads == {"obj", "other", "methods"}
    assert result.item_writes == {"obj", "?"}
    assert result.attribute_reads == {"obj", "values", "?", "rng"}
    assert result.attribute_writes == {"obj"}
    assert result.calls == {"values.append", "factory", "?", "numpy.random.sample"}
    assert result.mutations == {"obj", "values", "?", "buf", "rng"}
    assert result.dependency == "unknown"


def test_incomplete():
    source = """
try:
    for x in items:
        yield x
finally:
    cleanup()
"""
    result = _effects(source)
    assert result.dependency == "unknown"
    assert result.unsupported == {"Try"}
    assert result.control == {"Yield"}


def test_unreachable():
    result = _effects("if False:\n    while True: pass")
    assert result.unsupported == {"unreachable"}
    assert result.dependency == "unknown"
    assert not result.may_raise


def test_wrong_scope():
    with pytest.raises(ValueError, match="outside scope"):
        summarize(FlowScope({}, [], []), ast.parse("while True: pass").body[0])
