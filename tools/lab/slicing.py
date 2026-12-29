"""Statement-level data slices for direct accumulator updates."""

import ast
from collections import defaultdict

from pysayme.vecexpr import _names
from .direct import reduction


def _dependencies(scope, loop):
    """Connect each top-level statement to all its in-loop reaching definitions."""
    graph, flow = scope.graph(), scope.flow()
    region = graph.loops[loop].blocks
    owner = {node: stmt for stmt in loop.body for node in ast.walk(stmt)}
    statements = {
        i: owner[graph.blocks[i].node] for i in region if graph.blocks[i].node in owner
    }
    dependencies = defaultdict(set)
    live = set()
    for i, stmt in statements.items():
        block = graph.blocks[i]
        for name in block.reads:
            for source in flow.reaching(i, name):
                if source in statements and statements[source] is not stmt:
                    dependencies[stmt].add(statements[source])
        for name in block.writes:
            if any(use not in region for use in flow.uses(i, name)):
                live.add(stmt)
    return dependencies, live


def closure(root, dependencies):
    pending, seen = [root], set()
    while pending:
        stmt = pending.pop()
        if stmt not in seen:
            seen.add(stmt)
            pending.extend(dependencies[stmt])
    return seen


def _barriers(loop, effects, selected, root, acc, live, *, pure_calls):
    if any(isinstance(stmt, (ast.For, ast.While, ast.AsyncFor)) for stmt in loop.body):
        yield "nested loop"
    if (
        loop.orelse
        or effects.control
        or any(isinstance(stmt, ast.If) for stmt in loop.body)
    ):
        yield "control flow"
    if effects.item_writes or effects.attribute_writes:
        yield "memory write"
    if effects.carried - {acc}:
        yield "additional carried state"
    if live - {root}:
        yield "live output outside update"
    for stmt in loop.body:
        if stmt is not root and acc in _names(stmt):
            yield "other accumulator access"
        if not pure_calls and any(
            isinstance(node, ast.Call) for node in ast.walk(stmt)
        ):
            yield "call in slice" if stmt in selected else "call outside slice"


def _resolve(node, bindings):
    if isinstance(node, ast.Name):
        return bindings.get(node.id, node)
    if isinstance(node, ast.Constant):
        return node
    if isinstance(node, ast.BinOp):
        return ast.BinOp(
            _resolve(node.left, bindings), node.op, _resolve(node.right, bindings)
        )
    raise ValueError("unsupported temporary expression")


def _inline(scope, loop, root, selected, candidate):
    """Substitute local values at their use sites without changing the replayed AST."""
    acc, op, rhs = candidate
    bindings = {}
    for stmt in loop.body:
        if stmt is root:
            rhs = _resolve(rhs, bindings)
            continue
        match stmt:
            case ast.Assign(targets=[ast.Name(id=name)], value=value):
                if name in scope.shared or name in (loop.target.id, acc):
                    raise ValueError("nonlocal or rebound temporary")
                if stmt not in selected and not (
                    isinstance(value, ast.Name)
                    and (value.id == loop.target.id or value.id in bindings)
                    or isinstance(value, ast.Constant)
                ):
                    raise ValueError("unmodeled statement outside slice")
                bindings[name] = _resolve(value, bindings)
            case _:
                raise ValueError("not a local assignment")
    return acc, op, rhs


def update(scope, loop, record, *, pure_calls=False):
    """Return the isolated update and collect source witnesses even on rejection."""
    effects = scope.effects(loop)
    roots = {s: r for s in loop.body if (r := reduction(s, effects.carried))}
    if not roots:
        raise ValueError("no isolated reduction")
    if len(loop.body) == 1 and not loop.orelse:
        return roots[loop.body[0]]
    dependencies, live = _dependencies(scope, loop)
    slices = {}
    for root, candidate in roots.items():
        selected = closure(root, dependencies)
        barriers = set(
            _barriers(
                loop, effects, selected, root, candidate[0], live, pure_calls=pure_calls
            )
        )
        if len(roots) > 1:
            barriers.add("multiple reductions")
        slices[root] = selected, sorted(barriers)
    if record is not None:
        record["slices"] = [
            {
                "update": root.op_id,
                "statements": [s.op_id for s in loop.body if s in selected],
                "edges": sorted(
                    [s.op_id, producer.op_id]
                    for s in selected
                    for producer in dependencies[s]
                ),
                "barriers": barriers,
            }
            for root, (selected, barriers) in slices.items()
        ]
    if len(roots) > 1:
        raise ValueError("multiple reductions")
    (stmt,) = roots
    selected, barriers = slices[stmt]
    if barriers:
        raise ValueError(barriers[0])
    if not isinstance(loop.target, ast.Name):
        raise ValueError("unpacked element")
    return _inline(scope, loop, stmt, selected, roots[stmt])
