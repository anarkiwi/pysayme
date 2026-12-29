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
    assert not result.regional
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
    assert not result.regional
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


def test_outer_alias_and_fresh_argument():
    source = """
out = []
for i in items:
    alias = out
    alias.append(i)
"""
    result = _effects(source)
    assert result.dependency == "shared-write"
    assert result.mutations == {"alias"}
    assert not result.containers.unresolved
    assert len(result.containers.appends) == 1
    assert len(result.containers.shared_writes) == 1
    assert result.may_raise


def test_nested_allocation_boundaries():
    source = """
for row in rows:
    buf = {}
    alias = buf
    for k in keys:
        alias[k] = row
"""
    scope = FlowScope({}, [], ast.parse(source).body)
    outer, inner = scope.iterations()
    assert scope.origins() is scope.origins()
    assert not scope.effects(outer).containers.shared_writes
    assert scope.effects(inner).containers.shared_writes == {outer.body[0].value}
    assert scope.effects(inner).dependency == "shared-write"


def test_observers_and_other_attribute_reads():
    source = """
d = {}
s = {1}
for i in items:
    keys = d.keys()
    values = d.values()
    pairs = d.items()
    clone = s.copy()
"""
    result = _effects(source)
    assert result.dependency == "independent"
    assert not result.mutations
    assert len(result.containers.observers) == 4
    assert _effects(source + "    field = d.extra\n").dependency == "unknown"


def test_unresolved_calls_are_site_specific():
    source = """
for i in items:
    a = []
    a.append(i)
    a.append(*args)
    a.append(value=i)
    a.extend(i)
    a = factory()
    a.append(i)
    a[k] = i
"""
    result = _effects(source)
    assert len(result.containers.appends) == 1
    assert len(result.containers.unresolved) == 5
    assert not result.containers.shared_writes
    assert result.dependency == "unknown"
    assert result.mutations == {"a", "i", "?"}


@pytest.mark.parametrize("head", ["while out[-1]", "for item in alias"])
def test_collection_observed_by_loop_header(head):
    source = f"out = [1]\nalias = out\n{head}:\n    out.append(0)"
    facts = _effects(source).containers
    assert facts.reused_outputs == facts.shared_writes
    assert len(facts.reused_outputs) == 1


def test_regional_carried():
    source = """
with setup():
    initialize()
for i in items:
    if False:
        skipped = other
    total += i
cleanup = lambda: total
"""
    result = _effects(source)
    assert result.regional
    assert result.unsupported == {"With", "Lambda"}
    assert result.reads == {"i", "total"}
    assert result.writes == {"i", "total"}
    assert result.carried == {"total"}
    assert result.dependency == "carried"


def test_regional_nested_loop():
    source = """
for row in rows:
    with setup():
        prepare()
    while n:
        n -= 1
"""
    scope = FlowScope({}, [], ast.parse(source).body)
    outer, inner = scope.iterations()
    assert not scope.effects(outer).regional
    assert not scope.effects(outer).writes
    assert scope.effects(inner).regional
    assert scope.effects(inner).carried == {"n"}


@pytest.mark.parametrize(
    "source",
    [
        "for i in (v for v in items): total += i",
        "for i in items: total += i\nelse: yield total",
        "while (yield n): n -= 1",
        "if False:\n    while n: n -= 1\nyield n",
    ],
)
def test_region_unavailable(source):
    result = _effects(source)
    assert not result.regional
    assert not (result.reads or result.writes or result.carried)
    assert result.dependency == "unknown"


def test_regional_no_alias_or_independence_claim():
    source = """
out = []
for i in items:
    out.append(i)
yield out
"""
    result = _effects(source)
    assert result.regional
    assert result.reads == {"i", "out"}
    assert result.containers.unresolved
    assert not result.containers.shared_writes
    assert result.dependency == "unknown"
    assert _effects("yield items\nfor i in items: x = i").dependency == "unknown"
