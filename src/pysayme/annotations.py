"""Advisory scalar hints for reads reached only by agreeing parameter copies."""

import ast
from types import MappingProxyType

from .dataflow import _propagate

_HINTS = {1: "int", 2: "float", 4: "bool"}
_UNKNOWN = 8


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


def _copies(scope):
    for node in scope.nodes():
        match node:
            case ast.Assign(targets=targets, value=ast.Name() as source):
                for target in targets:
                    if isinstance(target, ast.Name):
                        yield target, source
            case ast.AnnAssign(target=ast.Name() as target, value=ast.Name() as source):
                yield target, source
            case ast.NamedExpr(target=target, value=ast.Name() as source):
                yield target, source


def infer(scope):
    """Map loads to a syntactic parameter hint, never proof of runtime type."""
    hints = {
        p.arg: bit
        for p in scope.params
        if isinstance(p.annotation, ast.Name)
        for bit, name in _HINTS.items()
        if p.annotation.id == name
        and name not in scope.al
        and name not in scope.module_bindings
    }
    if not hints or "*" in scope.al or not scope.graph().complete:
        return MappingProxyType({})
    graph, flow = scope.graph(), scope.flow()
    reads = {graph.blocks[i].node: i for i in flow.reachable if graph.blocks[i].reads}
    copies = dict(_copies(scope))
    seed = [0] * len(graph.blocks)
    edges = [[] for _ in graph.blocks]
    for i in _unbound(graph, flow):
        seed[i] = _UNKNOWN
    for node, i in reads.items():
        for definition in flow.reaching(i, node.id):
            if definition == graph.entry:
                seed[i] |= hints.get(node.id, _UNKNOWN)
            else:
                source = copies.get(graph.blocks[definition].node)
                if source in reads:
                    edges[reads[source]].append(i)
                else:
                    seed[i] |= _UNKNOWN
    _, kinds = _propagate(reads.values(), edges, seed, [0] * len(edges))
    return MappingProxyType(
        {
            node: _HINTS[kinds[i]]
            for node, i in reads.items()
            if isinstance(node.ctx, ast.Load) and kinds[i] in _HINTS
        }
    )
