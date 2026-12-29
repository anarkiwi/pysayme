"""Snapshot-local call summaries over replayed Python scopes."""

import ast
from collections import defaultdict, deque

from pysayme.vecexpr import _is_array_annotation

from . import numeric


def _annotation(node, scope):
    if isinstance(node, ast.Constant):
        if node.value is None:
            return "none"
        if isinstance(node.value, str):
            try:
                node = ast.parse(node.value, mode="eval").body
            except SyntaxError:
                return None
    if isinstance(node, ast.Subscript):
        node = node.value
    if isinstance(node, (ast.Name, ast.Attribute)) and _is_array_annotation(
        node, like=False
    ):
        return "array"
    if (
        not isinstance(node, ast.Name)
        or node.id in scope.module_bindings
        or node.id in scope.al
    ):
        return None
    if node.id in {"str", "int", "float", "complex", "bytes", "bool"}:
        return node.id
    return {
        "list": "sequence",
        "tuple": "sequence",
        "dict": "mapping",
        "set": "set",
    }.get(node.id)


def _returns(fn, scope):
    annotation = _annotation(fn.returns, scope)
    if annotation:
        return annotation, []
    graph = scope.graph()
    if not graph.complete:
        return "dynamic", []
    exits = [
        graph.blocks[i] for i in graph.pred[graph.exit] if i in scope.flow().reachable
    ]
    return None, [
        b.node.value if b.kind == "return" else None for b in exits if b.kind != "raise"
    ]


def _effects(scope):
    for node in scope.nodes():
        if isinstance(node, ast.stmt) and not isinstance(
            node, (ast.Expr, ast.Pass, ast.Return)
        ):
            return None
        if isinstance(node, ast.expr) and not isinstance(
            node,
            (
                ast.Call,
                ast.Name,
                ast.Constant,
                ast.List,
                ast.Tuple,
                ast.Set,
                ast.Dict,
                ast.BinOp,
                ast.Compare,
            ),
        ):
            return None
    return [n for n in scope.nodes() if isinstance(n, ast.expr)]


def _summary(exits, expressions, results):
    annotation, values = exits
    kinds = {results[v][0] if v else "none" for v in values}
    kind = annotation or (kinds.pop() if len(kinds) == 1 else "dynamic")
    effects = (
        {results[n][1] for n in expressions} if expressions is not None else {"unknown"}
    )
    if effects <= {"pure", "read"}:
        return kind, "read" if "read" in effects else "pure"
    if effects <= {"pure", "allocate"}:
        return kind, "allocate"
    return kind, "unknown"


def _dependencies(scopes, sources, results, edges):
    users = defaultdict(list)
    summaries = {}
    for fn in set(edges.values()):
        exits = _returns(fn, scopes[fn])
        effects = _effects(scopes[fn])
        summaries[fn] = (exits, effects)
        for node in [*exits[1], *(effects or [])]:
            if node:
                users[node].append(fn)
    for call, fn in edges.items():
        users[fn].append(call)
        results[call.func] = ("function", "read")
    for load, source in sources.items():
        users[source].append(load)
    operators = []
    for node in results:
        if args := numeric.operands(node):
            operators.append(node)
            for arg in args:
                users[arg].append(node)
    return users, summaries, operators


def refine(scopes, sources, results, edges, modeled, local):
    """Revisit consumers when a kind, effect or exact builtin type becomes known."""
    users, summaries, operators = _dependencies(scopes, sources, results, edges)
    exact = numeric.seeds(results, modeled)
    pending = deque([*sources, *operators, *summaries])
    while pending:
        node = pending.popleft()
        proven = False
        if node in summaries:
            value = _summary(*summaries[node], results)
        elif node in edges:
            value = results[edges[node]]
        elif node in sources:
            value = results[sources[node]][0], "read"
            proven = node in local and sources[node] in exact
        else:
            value = numeric.evaluate(node, results, exact)
            proven = value[1] == "pure"
        if results.get(node) != value or (proven and node not in exact):
            if proven:
                exact.add(node)
            results[node] = value
            pending.extend(users[node])
    for fn in summaries:
        del results[fn]
    return exact


def _observations(scope, edges, modeled):
    for node in scope.nodes():
        if isinstance(node, (ast.Subscript, ast.Attribute)):
            action = "read" if isinstance(node.ctx, ast.Load) else "write"
            yield f"{type(node).__name__}.{action}"
        elif (
            isinstance(node, ast.Name)
            and node.id in scope.shared
            and not isinstance(node.ctx, ast.Load)
        ):
            yield "shared.write"
        elif isinstance(node, ast.Raise):
            yield "raise"
        elif isinstance(node, ast.Call) and node not in edges:
            yield from modeled.get(node, ("unresolved.call",))


def observations(scopes, edges, modeled):
    """Union syntactic effect witnesses through the reverse call graph."""
    targets = set(edges.values())
    callers = defaultdict(set)
    found = {}
    for fn in targets:
        scope = scopes[fn]
        found[fn] = set(_observations(scope, edges, modeled))
        for node in scope.nodes():
            if node in edges:
                callers[edges[node]].add(fn)
    pending = deque(targets)
    while pending:
        fn = pending.popleft()
        for caller in callers[fn]:
            if not found[fn] <= found[caller]:
                found[caller].update(found[fn])
                pending.append(caller)
    return {call: sorted(found[fn]) for call, fn in edges.items()}
