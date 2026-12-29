"""Review repeated computations whose input bindings are stable across iterations."""

import ast
from collections import Counter, defaultdict, deque

from .slicing import closure


def _body(loop):
    """Visit only the loop's own repeated syntax."""
    pending = list(loop.body)
    if isinstance(loop, ast.While):
        pending.append(loop.test)
    while pending:
        node = pending.pop()
        if isinstance(
            node,
            (
                ast.For,
                ast.While,
                ast.AsyncFor,
                ast.Lambda,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.ListComp,
                ast.SetComp,
                ast.DictComp,
                ast.GeneratorExp,
            ),
        ):
            continue
        yield node
        pending.extend(ast.iter_child_nodes(node))


def _repeated(graph, region, flow):
    """Reachable blocks on paths returning to this header."""
    predecessors = {
        i: [p for p in graph.pred[i] if p in region.blocks and p in flow.reachable]
        for i in region.blocks
    }
    seen = closure(region.header, predecessors)
    return {graph.blocks[i].node: i for i in seen if graph.blocks[i].reads}


def _bindings(scope, region, nodes, reads):
    graph, flow = scope.graph(), scope.flow()
    assignments = {}
    for node in nodes:
        match node:
            case ast.Assign(targets=[ast.Name() as target]) | ast.AnnAssign(
                target=ast.Name() as target
            ):
                assignments[target] = node.value
    bindings = {}
    for load, i in reads.items():
        if load.id in scope.shared:
            continue
        defs = flow.reaching(i, load.id)
        if len(defs) != 1:
            continue
        (source,) = defs
        if not flow.dominates(source, i):
            continue
        if source not in region.blocks:
            bindings[load] = ()
        elif value := assignments.get(graph.blocks[source].node):
            bindings[load] = (value,)
    return bindings


def _graph(nodes, bindings, reads, links):
    """Missing operands prevent propagation, including through dependent copies."""
    inputs = {}
    roots = set()
    symbols = set()
    for node in nodes:
        match node:
            case ast.Constant():
                inputs[node] = ()
            case ast.Name() if node in bindings:
                inputs[node] = bindings[node]
            case ast.BinOp():
                inputs[node] = (node.left, node.right)
                roots.add(node)
            case ast.UnaryOp():
                inputs[node] = (node.operand,)
            case ast.List(ctx=ast.Load()) | ast.Tuple(ctx=ast.Load()):
                inputs[node] = node.elts
            case ast.Call() if node.op_id in links:
                base = node.func
                while isinstance(base, ast.Attribute):
                    symbols.add(base)
                    inputs[base] = (base.value,)
                    base = base.value
                if base in reads:
                    symbols.add(base)
                    inputs[base] = ()
                inputs[node] = (
                    node.func,
                    *node.args,
                    *(kw.value for kw in node.keywords),
                )
                roots.add(node)
    return inputs, roots, symbols


def _stable(inputs):
    users = defaultdict(list)
    remaining = {}
    for node, children in inputs.items():
        remaining[node] = len(children)
        for child in children:
            users[child].append(node)
    queue = deque(n for n, count in remaining.items() if not count)
    while queue:
        node = queue.popleft()
        for user in users[node]:
            remaining[user] -= 1
            if not remaining[user]:
                queue.append(user)
    return {node for node, count in remaining.items() if not count}


def _barriers(chain, results, links, symbols):
    for node in chain - symbols:
        value, effect = results[node]
        if value == "dynamic":
            yield "dynamic " + type(node).__name__
        if effect == "unknown":
            yield "dispatch " + type(node).__name__
        if effect == "allocate":
            yield "allocation identity"
        if node.op_id in links:
            yield from links[node.op_id][1]


def analyze(scope, loop, results, links, exact=frozenset()):
    graph = scope.graph()
    if not graph.complete or loop not in graph.loops:
        return {"status": "unsupported CFG", "candidates": []}
    region = graph.loops[loop]
    flow = scope.flow()
    reads = _repeated(graph, region, flow)
    nodes = list(_body(loop))
    bindings = _bindings(scope, region, nodes, reads)
    inputs, roots, symbols = _graph(nodes, bindings, reads, links)
    candidates = []
    for root in sorted(roots & _stable(inputs), key=lambda n: n.op_id):
        chain = closure(root, inputs)
        anchors = [reads[n] for n in chain if n in reads]
        if not anchors:
            continue
        conditional = any(
            not flow.dominates(i, b)
            for i in anchors
            for b in region.backedges
            if b in flow.reachable
        )
        barriers = sorted(set(_barriers(chain, results, links, symbols)))
        checks = (
            sorted(
                [n.op_id, results[n][0]]
                for n in chain - exact - symbols
                if isinstance(n, ast.Name) and not bindings.get(n)
            )
            if barriers == ["dispatch BinOp"]
            else []
        )
        candidates.append(
            {
                "root": root.op_id,
                "line": root.lineno,
                "operation": type(root).__name__,
                "dependencies": sorted(n.op_id for n in chain if n is not root),
                "copies": sorted(
                    [load.op_id, bindings[load][0].op_id]
                    for load in chain
                    if bindings.get(load)
                ),
                "conditional": conditional,
                "barriers": barriers,
                "checks": checks,
            }
        )
    return {"status": "analyzed", "candidates": candidates}


def summarize(rows):
    counts = Counter()
    barriers = Counter()
    needs = Counter()
    for row in rows:
        study = row["partial"]
        counts[study["status"]] += 1
        cases = study["candidates"]
        if not cases:
            continue
        counts["loops"] += 1
        counts["outside"] += int(not row["eligible"])
        counts["chains"] += len(cases)
        counts["classified"] += sum(not c["barriers"] for c in cases)
        counts["classified_outside"] += int(
            not row["eligible"] and any(not c["barriers"] for c in cases)
        )
        barriers.update({b for c in cases for b in c["barriers"]})
        counts["conditional"] += sum(c["conditional"] for c in cases)
        if not row["eligible"]:
            sets = {frozenset(c["barriers"]) for c in cases}
            needs.update(
                tuple(sorted(s)) for s in sets if s and not any(t < s for t in sets)
            )
    return {
        "counts": counts,
        "barriers": barriers,
        "needs": [
            {"barriers": list(group), "loops": n}
            for group, n in sorted(needs.items(), key=lambda item: (-item[1], item[0]))
        ],
    }
