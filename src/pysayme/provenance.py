"""Solve scope-wide array kinds in dependency order."""

import ast
from collections import defaultdict

from .dataflow import _postorder
from .vecexpr import (
    ARRAY,
    ELEM,
    NUMBA,
    _array,
    _dotted,
    _assigned_name,
    _is_array_annotation,
    _names,
    numbers,
)


def _components(users, inputs):
    """Kosaraju traversal with explicit stacks for long assignment chains."""
    users[None] = inputs.keys()  # Virtual root reaches every definition.
    order = _postorder(None, users)
    order.pop()
    seen = set(inputs)
    while order:
        root = order.pop()
        if root in seen:
            group = {root}
            seen.remove(root)
            stack = [root]
            while stack:
                more = inputs[stack.pop()] & seen
                seen.difference_update(more)
                group.update(more)
                stack.extend(more)
            yield group


def _definitions(scope):
    definitions = defaultdict(list)
    for p in scope.params:
        if p.annotation is not None and _is_array_annotation(p.annotation, scope.like):
            definitions[p.arg].append(p)
    for node in scope.nodes():
        name = _assigned_name(node)
        if name is not None:
            definitions[name].append(node.value)
            arr = scope.length_of(node.value)
            if arr is not None:
                scope.lens[name] = arr
            if scope.is_small(node.value):
                scope.small.add(name)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            definitions[node.target.id].append(
                ast.BinOp(node.target, node.op, node.value)
            )
        elif isinstance(node, ast.For):
            for target in _names(node.target):
                definitions[target].append(node)
    return definitions


def _kind(scope, name, definitions):
    kinds = set()
    for value in definitions:
        if isinstance(value, ast.arg):
            kinds.add(ARRAY)
        elif isinstance(value, ast.For):
            src = scope.source(value.iter, value.target, check_small=False)
            if src and name in src.elems:
                kinds.add(ELEM)
            if src and name == src.idx:
                kinds.add(None)
        else:
            kinds.add(scope.kind(value))
    return kinds.pop() if len(kinds) == 1 else None


def settle(scope):
    """Solve recursive groups synchronously. Widen contradictory facts to unknown."""
    definitions = _definitions(scope)
    users, inputs = defaultdict(set), {}
    for name, values in definitions.items():
        deps = inputs[name] = set()
        for value in values:
            if not isinstance(value, ast.arg):
                deps.update(_names(value.iter if isinstance(value, ast.For) else value))
        for dep in deps:
            users[dep].add(name)

    for group in _components(users, inputs):
        pending, conflicts = group, set()
        while pending:
            changes = {n: _kind(scope, n, definitions[n]) for n in pending}
            pending = set()
            for name, kind in changes.items():
                if scope.env.get(name) == kind:
                    continue
                if name in scope.env:
                    del scope.env[name]
                    conflicts.add(name)
                else:
                    scope.env[name] = kind
                pending.update(users[name] & group)
            pending.difference_update(conflicts)
    numbers(scope, users)


def compiled(fn, aliases):
    for d in fn.decorator_list:
        node = d.func if isinstance(d, ast.Call) else d
        dotted = _dotted(node) or ""
        full = aliases.get(dotted.split(".")[0], dotted.split(".")[0])
        if (
            full.split(".")[0] in ("numba", "cython")
            or dotted.rsplit(".", 1)[-1] in NUMBA
        ):
            return True
    return False


def untyped_loops(scope, findings):
    """Unmatched for loops over parameters with no annotation or local rebinding."""
    unknown = {
        p.arg for p in scope.params if p.annotation is None and scope.once(p.arg)
    }
    if not unknown:
        return
    matched = {f.line for f in findings}
    for node, loop in scope.iterations().items():
        if node.lineno in matched or loop.kind in ("predicate", "items"):
            continue
        inputs = loop.inputs
        if loop.kind == "range":
            inputs = (scope.bound(loop.stop)[0],)
        for source in inputs:
            root = _array(source)
            if isinstance(root, ast.Subscript) and isinstance(root.slice, ast.Slice):
                root = root.value
            if isinstance(root, ast.Name) and root.id in unknown:
                yield node.lineno
                break
