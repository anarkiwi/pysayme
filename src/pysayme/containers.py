"""Direct effects of methods on containers with known allocation sites."""

import ast
from typing import NamedTuple


class ContainerEffects(NamedTuple):
    """Call sites by effect and allocation sites written by repeated steps."""

    observers: frozenset[ast.Call]
    appends: frozenset[ast.Call]
    unresolved: frozenset[ast.Call]
    shared_writes: frozenset[ast.expr]
    reused_outputs: frozenset[ast.expr]
    other_attributes: frozenset[ast.Attribute]


def _method(node, sites):
    if (
        not isinstance(node.func, ast.Attribute)
        or node.keywords
        or any(isinstance(arg, ast.Starred) for arg in node.args)
    ):
        return None
    site = sites.get(node.func.value)
    if site is None:
        return None
    method = node.func.attr
    if not node.args and (
        method == "copy"
        or (isinstance(site, ast.Dict) and method in ("items", "keys", "values"))
    ):
        return "observe"
    if isinstance(site, ast.List) and method == "append" and len(node.args) == 1:
        return "append"
    return None


def analyze(loop, nodes, sites):
    """Resolve each call independently, even for identical receiver spellings."""
    observers, appends, unresolved = set(), set(), set()
    inside, writes, attributes = set(), set(), set()
    for node in nodes:
        if isinstance(node, ast.Call):
            match _method(node, sites):
                case "observe":
                    observers.add(node)
                case "append":
                    appends.add(node)
                    writes.add(sites[node.func.value])
                case _:
                    unresolved.add(node)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            attributes.add(node)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            site = sites.get(node.value)
            if isinstance(site, (ast.List, ast.Dict)):
                writes.add(site)
        elif isinstance(node, (ast.List, ast.Dict, ast.Set)):
            inside.add(node)
    attributes.difference_update(call.func for call in observers | appends)
    receivers = {call.func.value for call in appends}
    outputs = {sites[node] for node in receivers} - inside
    reused = {
        sites[node]
        for node in nodes
        if node not in receivers and sites.get(node) in outputs
    }
    if isinstance(loop, ast.For) and sites.get(loop.iter) in outputs:
        reused.add(sites[loop.iter])
    return ContainerEffects(
        frozenset(observers),
        frozenset(appends),
        frozenset(unresolved),
        frozenset(writes - inside),
        frozenset(reused),
        frozenset(attributes),
    )
