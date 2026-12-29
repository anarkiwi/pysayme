"""Explicit effects of repeated loop steps, excluding initial iterable and else."""

import ast
from collections import defaultdict, deque
from typing import NamedTuple

from . import containers
from .dataflow import _postorder
from .passes import analysis
from .vecexpr import _own

_CONTROL = (
    ast.Return,
    ast.Raise,
    ast.Assert,
    ast.Break,
    ast.Continue,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.Import,
    ast.ImportFrom,
)
_MEMORY = (ast.Attribute, ast.Subscript)


class Effects(NamedTuple):
    """Syntactic memory roots and graph-local dependencies.

    A root of '?' denotes an indirect expression. Different roots may alias.
    Calls retain their spelling separately from resolved effects. Mutations
    include possible in-place operators, method receivers and call arguments.
    Regional facts describe a loop within an incomplete scope, conditional on
    reaching the header. The scope blockers still apply to alias analysis.
    """

    reads: frozenset[str]
    writes: frozenset[str]
    carried: frozenset[str]
    item_reads: frozenset[str]
    item_writes: frozenset[str]
    attribute_reads: frozenset[str]
    attribute_writes: frozenset[str]
    mutations: frozenset[str]
    calls: frozenset[str]
    control: frozenset[str]
    may_raise: bool
    containers: containers.ContainerEffects
    unsupported: frozenset[str]
    regional: bool = False

    @property
    def dependency(self):
        """Explicit dependence only. Independence cannot justify code motion."""
        if self.carried:
            return "carried"
        if self.containers.shared_writes:
            return "shared-write"
        if any(
            (
                self.unsupported,
                self.mutations,
                self.containers.unresolved,
                self.control,
                self.item_reads,
                self.containers.other_attributes,
            )
        ):
            return "unknown"
        return "independent"


def _carried(graph, region, reachable):
    """A write can reach a backedge and a read can precede the next write.

    Both searches stay inside the loop. An exit followed by re-entry through
    an enclosing loop must not count as a backedge of the inner loop.
    """
    pending = list(region.backedges)
    seen = {region.header}
    names = set()
    while pending:
        index = pending.pop()
        if index in region.blocks and index in reachable and index not in seen:
            seen.add(index)
            names.update(graph.blocks[index].writes)
            pending.extend(graph.pred[index])

    # Each bit represents a previous iteration's binding still available.
    bits = {name: 1 << i for i, name in enumerate(names)}
    queue = deque([(region.header, (1 << len(bits)) - 1)])
    visited = defaultdict(int)
    carried = set()
    while queue:
        index, mask = queue.popleft()
        mask &= ~visited[index]
        if mask:
            visited[index] |= mask
            block = graph.blocks[index]
            carried.update(name for name in block.reads if mask & bits.get(name, 0))
            for name in block.writes:
                mask &= ~bits.get(name, 0)
            queue.extend(
                (dest, mask) for dest in graph.succ[index] if dest in region.blocks
            )
    return frozenset(carried)


def _root(expr):
    while isinstance(expr, _MEMORY):
        expr = expr.value
    return expr.id if isinstance(expr, ast.Name) else "?"


def _syntax(scope, loop):
    head = loop.target if isinstance(loop, ast.For) else loop.test
    accesses = defaultdict(set)
    mutations, calls, control = set(), set(), set()
    may_raise = isinstance(loop, ast.For)
    nodes = tuple(_own([head, *loop.body]))
    resolved = containers.analyze(loop, nodes, scope.origins(), scope.call_effects())
    for node in nodes:
        if not isinstance(
            node,
            (
                ast.Constant,
                ast.Pass,
                ast.Break,
                ast.Continue,
                ast.Return,
                ast.If,
                ast.While,
                ast.Expr,
            ),
        ):
            may_raise = True
        if isinstance(node, _MEMORY):
            store = not isinstance(node.ctx, ast.Load)
            accesses[type(node), store].add(_root(node))
            if store:
                mutations.add(_root(node))
        elif isinstance(node, ast.AugAssign):
            mutations.add(_root(node.target))
            if isinstance(node.target, _MEMORY):
                accesses[type(node.target), False].add(_root(node.target))
        elif isinstance(node, ast.Call):
            calls.add(scope.res(node.func) or "?")
            if node in resolved.observers or node in resolved.library:
                continue
            if isinstance(node.func, ast.Attribute):
                mutations.add(_root(node.func.value))
            if node in resolved.appends:
                continue
            mutations.update(map(_root, node.args))
            mutations.update(_root(kw.value) for kw in node.keywords)
        elif isinstance(node, _CONTROL):
            control.add(type(node).__name__)
    for kind in (ast.Subscript, ast.Attribute):
        yield frozenset(accesses[kind, False])
        yield frozenset(accesses[kind, True])
    yield from map(frozenset, (mutations, calls, control))
    yield may_raise
    yield resolved


@analysis
def _partial_graph(scope):
    """Index opaque sites and structural reachability without global dataflow."""
    graph = scope.graph()
    opaque = frozenset(block.node for block in graph.blocks if block.kind == "opaque")
    return opaque, frozenset(_postorder(graph.entry, graph.succ))


def summarize(scope, loop: ast.For | ast.While) -> Effects:
    """Report partial syntax even when graph facts are unavailable."""
    graph = scope.graph()
    if loop not in scope.iterations():
        raise ValueError("loop outside scope")
    reads, writes = set(), set()
    carried = frozenset()
    unsupported = graph.unsupported
    region = graph.loops.get(loop)
    regional = False
    if graph.complete:
        reachable = scope.flow().reachable
        if region.header not in reachable:
            unsupported = frozenset({"unreachable"})
    elif region is not None:
        opaque, reachable = _partial_graph(scope)
        regional = region.header in reachable and opaque.isdisjoint(ast.walk(loop))
    if regional or not unsupported:
        for index in region.blocks:
            if index in reachable:
                reads.update(graph.blocks[index].reads)
                writes.update(graph.blocks[index].writes)
        carried = _carried(graph, region, reachable)
    return Effects(
        frozenset(reads),
        frozenset(writes),
        carried,
        *_syntax(scope, loop),
        unsupported,
        regional,
    )
