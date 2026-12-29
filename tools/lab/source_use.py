"""Source review sites based on normal-path local binding flow."""

import ast
from itertools import pairwise

from pysayme.extract import SCOPES
from pysayme.passes import analysis
from pysayme.vecexpr import _names

from .partial import _body

_NESTED = (*SCOPES, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)


@analysis
def local_names(scope):
    """Nonshared function names under the assumption of no frame introspection."""
    if not scope.local:
        return frozenset()
    names = set(scope.parameters).union(scope.binds).difference(scope.shared)
    for node in scope.nodes():
        if isinstance(node, _NESTED):
            names.difference_update(_names(node))
        elif isinstance(node, ast.Call) and scope.res(node.func) in {
            "locals",
            "vars",
            "dir",
            "exec",
            "eval",
            "sys._getframe",
            "inspect.currentframe",
        }:
            return frozenset()
    return frozenset(names)


@analysis
def _bindings(scope):
    return {
        block.node: i
        for i, block in enumerate(scope.graph().blocks)
        if block.kind == "bind" and i in scope.flow().reachable
    }


def _unused(scope, loop, names):
    """Retain the expression and review any effect of changing result lifetime."""
    for stmt in _body(loop):
        match stmt:
            case ast.Assign(targets=[ast.Name(id=name) as target], value=value):
                if (
                    name not in names
                    or name.startswith("_")
                    or isinstance(value, (ast.Name, ast.Constant))
                ):
                    continue
                site = _bindings(scope).get(target)
                if site is not None and not scope.flow().live_out(site, name):
                    yield {
                        "kind": "unused binding",
                        "op": stmt.op_id,
                        "line": stmt.lineno,
                        "target": target.op_id,
                        "value": value.op_id,
                    }


@analysis
def _initializers(scope):
    suites = [scope.body]
    for node in scope.nodes():
        if isinstance(node, (ast.If, ast.For, ast.While)):
            suites.extend((node.body, node.orelse))
    return {
        loop: stmt
        for suite in suites
        for stmt, loop in pairwise(suite)
        if isinstance(loop, ast.For) and isinstance(stmt, ast.Assign)
    }


def _collection(scope, loop, names):
    """Identify an observable fresh output and a target dead after exhaustion."""
    match _initializers(scope).get(loop), loop:
        case (
            ast.Assign(targets=[ast.Name(id=out)], value=ast.List(elts=[]) as origin),
            ast.For(target=ast.Name(id=item), body=[stmt], orelse=[]),
        ) if {out, item} <= names and scope.single(out):
            pass
        case _:
            return
    if isinstance(stmt, ast.If) and not stmt.orelse and len(stmt.body) == 1:
        stmt = stmt.body[0]
    if not isinstance(stmt, ast.Expr):
        return
    effects = scope.effects(loop).containers
    if (
        effects.appends != {stmt.value}
        or effects.reused_outputs
        or out in _names(loop.iter)
    ):
        return
    if scope.origins().get(stmt.value.func.value) is not origin:
        return
    graph, flow = scope.graph(), scope.flow()
    exhausted = graph.succ[graph.loops[loop].header][1]
    if flow.live_in(exhausted, out) and not flow.live_in(exhausted, item):
        yield {
            "kind": "list construction",
            "op": loop.op_id,
            "line": loop.lineno,
            "origin": origin.op_id,
            "append": stmt.value.op_id,
        }


def analyze(scope, loop):
    """Review only reachable loops in complete function graphs."""
    graph = scope.graph()
    if not graph.complete or graph.loops[loop].header not in scope.flow().reachable:
        return []
    names = local_names(scope)
    if not names:
        return []
    return [*_unused(scope, loop, names), *_collection(scope, loop, names)]
