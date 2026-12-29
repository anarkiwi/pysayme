"""Direct effects of methods on containers with known allocation sites."""

import ast
from typing import NamedTuple

from .callfacts import allocation


class ContainerEffects(NamedTuple):
    """Call sites by effect and allocation sites written by repeated steps."""

    observers: frozenset[ast.Call]
    appends: frozenset[ast.Call]
    library: frozenset[ast.Call]
    unresolved: frozenset[ast.Call]
    shared_writes: frozenset[ast.expr]
    reused_outputs: frozenset[ast.expr]
    other_attributes: frozenset[ast.Attribute]


def _method(node, sites, calls):
    if (
        not isinstance(node.func, ast.Attribute)
        or node.keywords
        or any(isinstance(arg, ast.Starred) for arg in node.args)
    ):
        return None
    site = allocation(sites.get(node.func.value), calls)
    if site is None:
        return None
    method = node.func.attr
    if not node.args and (
        method == "copy" or (site is ast.Dict and method in ("items", "keys", "values"))
    ):
        return "observe"
    if site is ast.List and method == "append" and len(node.args) == 1:
        return "append"
    return None


def analyze(loop, nodes, sites, calls):
    """Resolve each call independently, even for identical receiver spellings."""
    observers, appends, unresolved = set(), set(), set()
    library = set()
    inside, writes, attributes = set(), set(), set()
    for node in nodes:
        if isinstance(node, ast.Call):
            if allocation(node, calls):
                inside.add(node)
            if node in calls and calls[node].effect != "unknown":
                library.add(node)
                continue
            match _method(node, sites, calls):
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
            if allocation(site, calls) in (ast.List, ast.Dict):
                writes.add(site)
        elif allocation(node, calls):
            inside.add(node)
    attributes.difference_update(call.func for call in observers | appends | library)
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
        frozenset(library),
        frozenset(unresolved),
        frozenset(writes - inside),
        frozenset(reused),
        frozenset(attributes),
    )
