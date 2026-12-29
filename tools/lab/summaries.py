"""Module-local call summaries over replayed Python scopes."""

import ast
from collections import defaultdict, deque

from pysayme.vecexpr import _is_array_annotation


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


def _bindings(tree):
    """Bindings outside the plain assignment and parameter counts."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.MatchAs, ast.MatchStar, ast.ExceptHandler)):
            yield node.name
        elif isinstance(node, ast.MatchMapping):
            yield node.rest
        elif isinstance(node, ast.alias):
            yield node.asname or node.name.partition(".")[0]


def resolve(tree, scopes):
    """Resolve bare calls from top-level functions and methods without closures."""
    module = scopes[None]
    blocked = set(_bindings(tree))
    if "*" in blocked:
        return {}
    targets = {
        fn.name: fn
        for fn in tree.body
        if isinstance(fn, ast.FunctionDef)
        and fn in scopes
        and not fn.decorator_list
        and module.single(fn.name)
        and fn.name not in blocked
        and not any(
            isinstance(n, (ast.Yield, ast.YieldFrom)) for n in scopes[fn].nodes()
        )
    }
    callers = set(tree.body)
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef):
            callers.update(cls.body)
    edges = {}
    for fn in callers.intersection(scopes):
        scope = scopes[fn]
        for node in scope.nodes():
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                name = node.func.id
                if (
                    name in targets
                    and not any(isinstance(arg, ast.Starred) for arg in node.args)
                    and all(kw.arg is not None for kw in node.keywords)
                    and name not in scope.binds
                    and name not in scope.parameters
                ):
                    edges[node] = targets[name]
    return edges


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
    kinds = {results[v.op_id][0] if v else "none" for v in values}
    kind = annotation or (kinds.pop() if len(kinds) == 1 else "dynamic")
    effects = (
        {results[n.op_id][1] for n in expressions}
        if expressions is not None
        else {"unknown"}
    )
    if effects <= {"pure", "read"}:
        return kind, "read" if "read" in effects else "pure"
    if effects <= {"pure", "allocate"}:
        return kind, "allocate"
    return kind, "unknown"


def _dependencies(tree, scopes, sources, results, edges):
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
        results[call.func.op_id] = ("function", "read")
    for load, source in sources.items():
        users[source].append(load)
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp):
            users[node.left].append(node)
            users[node.right].append(node)
    return users, summaries


def refine(tree, scopes, sources, results, binary):
    """Revisit consumers only when an operand or summary gains evidence."""
    edges = resolve(tree, scopes)
    if not edges:
        return edges
    users, summaries = _dependencies(tree, scopes, sources, results, edges)
    pending = deque(summaries)
    while pending:
        node = pending.popleft()
        if node in summaries:
            value = _summary(*summaries[node], results)
        elif node in edges:
            value = results[edges[node].op_id]
        elif node in sources:
            value = results[sources[node].op_id][0], "read"
        else:
            value = binary(node, results)
        if results.get(node.op_id) != value:
            results[node.op_id] = value
            pending.extend(users[node])
    for fn in summaries:
        del results[fn.op_id]
    return edges


def _observations(scope, edges):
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
            yield "unresolved.call"


def observations(scopes, edges):
    """Union syntactic effect witnesses through the reverse call graph."""
    targets = set(edges.values())
    callers = defaultdict(set)
    found = {}
    for fn in targets:
        scope = scopes[fn]
        found[fn] = set(_observations(scope, edges))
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
    return {call.op_id: (fn.op_id, sorted(found[fn])) for call, fn in edges.items()}
