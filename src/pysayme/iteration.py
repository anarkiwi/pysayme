"""Syntactic descriptions of synchronous iteration in one lexical scope."""

import ast
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Iteration:
    """Original loop, bound names and iterable expressions in source order.

    Bounds and zip strictness retain the explicit argument expressions. The
    original node retains unpacking, non-name stores and call options. A kind
    describes syntax only and implies no properties of the values at runtime.
    """

    node: ast.For | ast.While
    kind: str
    targets: tuple[str, ...]
    inputs: tuple[ast.expr, ...]
    start: ast.expr | None = None
    stop: ast.expr | None = None
    step: ast.expr | None = None
    strict: ast.expr | None = None


def _targets(target):
    """Names bound by a target, excluding reads inside attribute or item stores."""
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, ast.Starred):
        yield from _targets(target.value)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for part in target.elts:
            yield from _targets(part)


def _builtin(func, scope):
    if isinstance(func, ast.Name):
        head = func.id
    elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        head = func.value.id
        if scope.al.get(head) != "builtins":
            return None
    else:
        return None
    if (
        head in scope.binds
        or head in scope.parameters
        or head in scope.shared
        or "*" in scope.al
    ):
        return None
    if head not in scope.al:
        return head
    full = scope.res(func)
    return full.removeprefix("builtins.") if full.startswith("builtins.") else None


def _call(node, targets, scope):
    # pylint: disable=too-many-return-statements
    call = node.iter
    args = tuple(call.args)
    options = {k.arg: k.value for k in call.keywords}
    if len(options) != len(call.keywords) or any(
        isinstance(a, ast.Starred) for a in args
    ):
        return None
    if (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "items"
        and not (args or options)
    ):
        return Iteration(node, "items", targets, (call.func.value,))
    kind = _builtin(call.func, scope)
    match kind, args:
        case "range", (stop,) if not options:
            return Iteration(node, kind, targets, (), stop=stop)
        case "range", (_, _) | (_, _, _) if not options:
            return Iteration(node, kind, targets, (), *args)
        case "zip", _ if options.keys() <= {"strict"}:
            return Iteration(node, kind, targets, args, strict=options.get("strict"))
        case "enumerate", (source, start) if not options:
            return Iteration(node, kind, targets, (source,), start)
        case "enumerate", (_,) if options.keys() <= {"start"}:
            return Iteration(node, kind, targets, args, options.get("start"))
        case "enumerate", () if "iterable" in options and options.keys() <= {
            "iterable",
            "start",
        }:
            return Iteration(
                node, kind, targets, (options["iterable"],), options.get("start")
            )
        case "reversed", (_,) if not options:
            return Iteration(node, kind, targets, args)
        case "sorted", (_,) if options.keys() <= {"key", "reverse"}:
            return Iteration(node, kind, targets, args)
    return None


def describe(node: ast.For | ast.While, scope) -> Iteration:
    """Describe any synchronous loop, retaining unrecognized iterator calls."""
    if isinstance(node, ast.While):
        return Iteration(node, "predicate", (), (node.test,))
    targets = tuple(_targets(node.target))
    if isinstance(node.iter, ast.Call):
        return _call(node, targets, scope) or Iteration(
            node, "opaque", targets, (node.iter,)
        )
    return Iteration(node, "direct", targets, (node.iter,))
