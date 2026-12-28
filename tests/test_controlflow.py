"""CFG and dataflow integration over Python syntax."""

import ast
from textwrap import indent

import pytest

from pysayme import Config, vectorize


def _scope(body, params=""):
    tree = ast.parse(f"def f({params}):\n" + indent(body, "    "))
    return {name: sc for name, _, sc in vectorize.scopes(tree, Config())}["f"]


def _sites(graph, attr, name):
    return {i for i, block in enumerate(graph.blocks) if name in getattr(block, attr)}


def test_exhaustion_and_break():
    body = """
for i in items:
    if stop(i):
        break
else:
    i = fallback
return i
"""
    scope = _scope(body, "items")
    loop, ret = scope.body
    assert scope.iterations()[loop].kind == "direct"
    assert "graph" not in scope.passes.stats()
    graph, facts = scope.graph(), scope.flow()
    region = graph.loops[loop]
    assert region.iteration is scope.iterations()[loop]
    assert scope.passes.stats()["graph"][0] == 1
    assert scope.flow() is facts
    bind, exhausted = graph.succ[region.header]
    jump = graph.starts[loop.body[0].body[0]]
    assert region.parent is None
    assert exhausted == graph.starts[loop.orelse[0]]
    assert (jump, graph.starts[ret]) in region.exits
    assert (region.header, exhausted) in region.exits
    assert graph.starts[loop] not in region.blocks
    assert facts.dominates(graph.starts[loop], region.header)
    assert facts.reaching(graph.starts[ret], "i") == _sites(graph, "writes", "i")
    assert not facts.dominates(bind, graph.starts[ret])


def test_zero_trip_and_loop_carried_state():
    body = """
for x in xs:
    acc += x
return x, acc
"""
    scope = _scope(body, "x, acc, *xs, **options")
    graph, facts = scope.graph(), scope.flow()
    loop, ret = scope.body
    header = graph.loops[loop].header
    bind, exhausted = graph.succ[header]
    assert graph.blocks[graph.entry].writes == {"x", "acc", "xs", "options"}
    assert exhausted == graph.starts[ret]
    assert facts.reaching(exhausted, "x") == {graph.entry, bind}
    assert facts.live_out(header, "x")
    assert not facts.live_in(bind, "x")
    (update,) = _sites(graph, "writes", "acc") - {graph.entry}
    assert facts.uses(update, "acc") == _sites(graph, "reads", "acc")
    assert facts.reaching(header, "acc") == {graph.entry, update}


def test_nested_jumps_and_else_ownership():
    body = """
while ready():
    for x in xs:
        if skip(x):
            continue
        break
    else:
        continue
    break
else:
    finish()
return
"""
    scope = _scope(body)
    graph = scope.graph()
    outer, ret = scope.body
    inner, stop = outer.body
    child, parent = graph.loops[inner], graph.loops[outer]
    assert child.parent is outer
    assert set(child.blocks) < set(parent.blocks)
    assert graph.starts[inner.body[0].body[0]] in child.backedges
    assert graph.starts[inner.orelse[0]] in parent.backedges
    assert graph.succ[graph.starts[inner.body[1]]] == (graph.starts[stop],)
    assert (graph.starts[stop], graph.starts[ret]) in parent.exits
    assert graph.starts[outer.orelse[0]] not in parent.blocks
    assert scope.flow().live_in(parent.header, "ready")


def test_join_and_unreachable_definitions():
    body = """
if first:
    x = a
elif second:
    x = b
else:
    raise error
return x
x = never
"""
    scope = _scope(body)
    graph, facts = scope.graph(), scope.flow()
    branch, ret, dead = scope.body
    a = graph.starts[branch.body[0]]
    b = graph.starts[branch.orelse[0].body[0]]
    assert facts.reaching(graph.starts[ret], "x") == {
        graph.succ[a][0],
        graph.succ[b][0],
    }
    assert graph.starts[dead] not in facts.reachable
    assert not facts.live_in(graph.entry, "never")
    assert not facts.dominates(graph.starts[ret], graph.exit)


def _paths(graph):
    """Enumerate the read sequences on acyclic fixtures."""
    todo = [(graph.entry, ())]
    while todo:
        i, path = todo.pop()
        path += tuple(graph.blocks[i].reads)
        if i == graph.exit:
            yield path
        todo.extend((dest, path) for dest in graph.succ[i])


@pytest.mark.parametrize(
    "body, paths",
    [
        ("if not (a or b): c()", {"a", "ab", "abc"}),
        ("x = (a and b) or c", {"ac", "ab", "abc"}),
        ("return (x if a else y) + z", {"axz", "ayz"}),
        ("return a < b < c < d", {"ab", "abc", "abcd"}),
        ("if a < b < c: d()", {"ab", "abc", "abcd"}),
        ("assert a and b, c", {"ac", "abc", "ab"}),
        ("if False: never()", {""}),
        ("return {a:b, c:d, **e}", {"abcde"}),
        ("x[i] += y", {"xiy"}),
        ("a, *b, c[d] = e", {"ecd"}),
        ("x: int = a; y = b = x", {"ax"}),
    ],
)
def test_evaluation_order(body, paths):
    graph = _scope(body).graph()
    assert graph.complete
    assert {"".join(p) for p in _paths(graph)} == paths


def test_walrus_short_circuit_and_imports():
    body = """
import a.b
from pkg import other as c
if flag and (x := c(a)):
    pass
return x
"""
    scope = _scope(body, "x")
    graph, facts = scope.graph(), scope.flow()
    assert not facts.live_in(graph.entry, "a")
    assert not facts.live_in(graph.entry, "c")
    assert facts.reaching(graph.starts[scope.body[-1]], "x") == _sites(
        graph, "writes", "x"
    )


@pytest.mark.parametrize(
    "body,kind",
    [
        ("try: f()\nfinally: g()", "Try"),
        ("with lock: f()", "With"),
        ("yield from xs", "YieldFrom"),
        ("x = (y for y in ys)", "GeneratorExp"),
        ("x = [y async for y in ys]", "ListComp"),
        ("def inner():\n    return x", "FunctionDef"),
        ("del x", "Delete"),
    ],
)
def test_unsupported_has_no_flow_facts(body, kind):
    scope = _scope(body)
    assert scope.graph().unsupported == {kind}
    with pytest.raises(ValueError, match="incomplete"):
        scope.flow()


def test_comprehensions_shadow_targets_but_walrus_writes_escape():
    body = """
d = {k: (last := v) for k in k for v in rows[k] if keep(v)}
s = {v for v in d}
pairs = [[k for k in v] for v in s]
return last, k
"""
    scope = _scope(body, "k, last")
    graph, facts = scope.graph(), scope.flow()
    assert not _sites(graph, "reads", "v")
    assert len(_sites(graph, "reads", "k")) == 2
    assert _sites(graph, "writes", "k") == {graph.entry}
    assert facts.reaching(graph.starts[scope.body[-1]], "last") == _sites(
        graph, "writes", "last"
    )
    assert facts.live_in(graph.entry, "rows")
    assert facts.live_in(graph.entry, "keep")
    assert not facts.live_in(graph.entry, "s")
