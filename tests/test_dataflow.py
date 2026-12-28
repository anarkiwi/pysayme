"""Compare flow facts to direct reachability along paths cut at redefinitions."""

import pytest

from pysayme.controlflow import Block, Graph
from pysayme.dataflow import analyze


def _graph(*rows, entry=0):
    blocks = tuple(Block(None, "step", frozenset(r), frozenset(w)) for r, w, _ in rows)
    succ = tuple(edges for _, _, edges in rows)
    pred = tuple(
        tuple(i for i, edges in enumerate(succ) if j in edges) for j in range(len(rows))
    )
    return Graph(blocks, succ, pred, entry, len(rows) - 1, {}, {}, frozenset())


LOOP = _graph(
    ("", "xy", (1,)),
    ("p", "", (2, 6)),
    ("x", "x", (3, 4)),
    ("x", "y", (4,)),
    ("y", "", (1,)),
    ("x", "xy", (6,)),
    ("xy", "", ()),
)


def test_zero_trips_recurrence_and_dead_predecessor():
    facts = analyze(LOOP)
    assert facts.reachable == frozenset({0, 1, 2, 3, 4, 6})
    assert facts.reaching(6, "x") == {0, 2}
    assert facts.reaching(6, "y") == {0, 3}
    assert facts.uses(2, "x") == {2, 3, 6}
    assert facts.live_in(0, "p")
    assert not facts.live_in(0, "x")
    assert facts.live_out(0, "x")
    assert facts.dominates(1, 6)
    assert not facts.dominates(2, 6)
    assert not facts.dominates(5, 5)


def _paths(graph, starts, stop):
    """Reachable block entries, with no path continuing past a stop block."""
    reached, todo = set(), list(starts)
    while todo:
        node = todo.pop()
        if node not in reached:
            reached.add(node)
            if node not in stop:
                todo.extend(graph.succ[node])
    return reached


@pytest.mark.parametrize(
    "graph",
    [
        LOOP,
        _graph(("", "", ())),
        _graph(("x", "x", (0, 1)), ("x", "", ())),
        _graph(
            ("x", "y", (1,)),
            ("y", "x", (0, 1)),
            ("", "xy", (0, 1)),
            ("xy", "", ()),
            entry=2,
        ),
        _graph(
            ("", "x", (1, 2)),
            ("x", "y", (3,)),
            ("x", "xy", (3,)),
            ("xy", "y", (4, 5)),
            ("y", "x", (1,)),
            ("x", "", ()),
        ),
    ],
)
def test_against_cut_paths(graph):
    facts = analyze(graph)
    reachable = _paths(graph, [graph.entry], set())
    assert facts.reachable == reachable
    for block in range(len(graph.blocks)):
        bypass = _paths(graph, [graph.entry], {block}) - {block}
        for target in range(len(graph.blocks)):
            assert facts.dominates(block, target) == (target in reachable - bypass)
    for name in ("x", "y", "p", "absent"):
        writes = {b for b in reachable if name in graph.blocks[b].writes}
        reads = {b for b in reachable if name in graph.blocks[b].reads}
        after = {b: _paths(graph, graph.succ[b], writes) for b in reachable}
        for block in range(len(graph.blocks)):
            before = _paths(graph, [block], writes) if block in reachable else set()
            uses = after[block] & reads if block in writes else set()
            assert facts.uses(block, name) == uses
            assert facts.reaching(block, name) == {
                b for b in writes if block in after[b]
            }
            assert facts.live_in(block, name) == bool(before & reads)
            assert facts.live_out(block, name) == bool(after.get(block, set()) & reads)


def test_incomplete_graph():
    with pytest.raises(ValueError, match="incomplete"):
        analyze(LOOP._replace(unsupported=frozenset({"Try"})))
