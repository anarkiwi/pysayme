"""Definite origins of local bindings through direct copies and control flow."""

import ast
from types import MappingProxyType

from . import callfacts
from .dataflow import _propagate
from .passes import analysis

_UNKNOWN = 1


def _unbound(graph, flow):
    """Propagate possible lack of a binding from entry to the first write."""
    bits = {name: 1 << i for i, name in enumerate(flow.reads.masks)}
    seed = [0] * len(graph.blocks)
    seed[graph.entry] = sum(
        bit
        for name, bit in bits.items()
        if name not in graph.blocks[graph.entry].writes
    )
    kill = [sum(bits.get(name, 0) for name in b.writes) for b in graph.blocks]
    arriving, _ = _propagate(flow.reachable, graph.succ, seed, kill)
    return {
        i
        for i in flow.reachable
        for name in graph.blocks[i].reads
        if arriving[i] & bits[name]
    }


def _assignments(scope):
    for node in scope.nodes():
        match node:
            case ast.Assign(targets=targets, value=source):
                for target in targets:
                    if isinstance(target, ast.Name):
                        yield target, source
            case ast.AnnAssign(target=ast.Name() as target, value=source):
                yield target, source
            case ast.NamedExpr(target=target, value=source):
                yield target, source


@analysis
def _sources(scope):
    return MappingProxyType(dict(_assignments(scope)))


def propagate(scope, parameters, literals=(), *, definitions=None):
    """Keep loads reached by a single fact from every incoming path."""
    if not scope.graph().complete:
        return MappingProxyType({})
    sources = _sources(scope)
    facts = set(parameters.values())
    facts.update(value for value in sources.values() if isinstance(value, literals))
    if definitions:
        facts.update(definitions.values())
        sources = sources | definitions
    if not facts:
        return MappingProxyType({})
    bits = {fact: 1 << i for i, fact in enumerate(facts, 1)}
    values = {bit: fact for fact, bit in bits.items()}
    graph, flow = scope.graph(), scope.flow()
    reads = {graph.blocks[i].node: i for i in flow.reachable if graph.blocks[i].reads}
    seed = [0] * len(graph.blocks)
    edges = [[] for _ in graph.blocks]
    for i in _unbound(graph, flow):
        seed[i] = _UNKNOWN
    for node, i in reads.items():
        for definition in flow.reaching(i, node.id):
            source = (
                parameters.get(node.id)
                if definition == graph.entry
                else sources.get(graph.blocks[definition].node)
            )
            if source in reads:
                edges[reads[source]].append(i)
            else:
                seed[i] |= bits.get(source, _UNKNOWN)
    _, kinds = _propagate(reads.values(), edges, seed, [0] * len(edges))
    return MappingProxyType(
        {
            node: values[kinds[i]]
            for node, i in reads.items()
            if isinstance(node.ctx, ast.Load) and kinds[i] in values
        }
    )


def infer(scope):
    """Map loads to allocation sites. A site may execute more than once."""
    calls = scope.library_calls()
    return propagate(
        scope,
        {},
        definitions={
            target: value
            for target, value in _sources(scope).items()
            if callfacts.allocation(value, calls)
        },
    )


def numeric(scope, calls):
    """Seed exact builtin values on normal completion of assignments and ranges."""
    definitions = {
        target: kind
        for target, source in _sources(scope).items()
        if (kind := callfacts.number(source, calls, {}))
    }
    for loop in scope.iterations():
        if (
            isinstance(loop, ast.For)
            and isinstance(loop.target, ast.Name)
            and loop.iter in calls
            and calls[loop.iter].name == "builtins.range"
        ):
            definitions[loop.target] = "int"
    return propagate(scope, {}, definitions=definitions)
