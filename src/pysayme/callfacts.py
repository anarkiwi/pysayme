"""Resolve library names and return allocations without executing user code."""

import ast
from collections import Counter
from types import MappingProxyType
from typing import NamedTuple

from . import library, numeric
from .extract import _imported
from .vecexpr import _dotted


class Summary(NamedTuple):
    """Call-local behavior, excluding evaluation of the arguments."""

    name: str
    kind: str
    effect: str
    protocols: tuple[str, ...]


def bindings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.MatchAs, ast.MatchStar, ast.ExceptHandler)):
            yield node.name
        elif isinstance(node, ast.MatchMapping):
            yield node.rest
        elif isinstance(node, ast.alias):
            yield node.asname or node.name.partition(".")[0]


def environment(tree, module):
    """Accept unique unconditional imports and unshadowed builtin names."""
    counts = Counter(bindings(tree))
    blocked = module.binds.keys() | module.shared | counts.keys()
    imports = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import) or (
            isinstance(stmt, ast.ImportFrom) and not stmt.level
        ):
            for name, target, _ in _imported(stmt, [])[0]:
                if (
                    counts[name] == 1
                    and name not in module.binds
                    and name not in module.shared
                ):
                    imports[name] = target
    return frozenset(blocked), MappingProxyType(imports)


def infer(scope):
    """Keep protocol dispatch distinct from a known library target."""
    blocked, imports = scope.call_environment
    if "*" in blocked:
        return MappingProxyType({})
    result = {}
    for node in scope.nodes():
        if not isinstance(node, ast.Call):
            continue
        dotted = _dotted(node.func)
        if not dotted:
            continue
        root, dot, suffix = dotted.partition(".")
        if root in scope.binds or root in scope.parameters or root in scope.shared:
            continue
        if root in imports:
            name = imports[root] + dot + suffix
        elif not dot and root not in blocked:
            name = "builtins." + root
        else:
            continue
        if summary := library.lookup(name, node):
            result[node] = Summary(name, *summary)
    return MappingProxyType(result)


_CONSTRUCTORS = {
    "builtins.list": ast.List,
    "builtins.sorted": ast.List,
    "builtins.dict": ast.Dict,
    "builtins.set": ast.Set,
}


def allocation(site, calls):
    """Concrete container type on normal return, independent of argument effects."""
    if site in calls:
        return _CONSTRUCTORS.get(calls[site].name)
    return _DISPLAYS.get(type(site))


_DISPLAYS = {
    ast.List: ast.List,
    ast.ListComp: ast.List,
    ast.Dict: ast.Dict,
    ast.DictComp: ast.Dict,
    ast.Set: ast.Set,
    ast.SetComp: ast.Set,
}
_NUMBERS = {
    "builtins.len",
    "builtins.int",
    "builtins.float",
    "builtins.bool",
    "builtins.isinstance",
    "builtins.all",
    "builtins.any",
}
_UNARY = {
    "builtins.int",
    "builtins.float",
    "builtins.complex",
    "builtins.bool",
    "builtins.abs",
    "builtins.str",
}


def number(node, calls, loads):
    """Exact real builtin type on normal completion, excluding annotations."""
    if node in calls and calls[node].name in _NUMBERS:
        return calls[node].kind
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return type(node.value).__name__
    if args := numeric.operands(node):
        return numeric.result_kind(node.op, {number(arg, calls, loads) for arg in args})
    return loads.get(node)


def _effect(node, name, calls, origins, loads):
    if not library.positional(node):
        return None
    args = node.args
    if name == "builtins.len" and len(args) == 1:
        arg = args[0]
        return "read" if allocation(origins.get(arg, arg), calls) else None
    kinds = [number(arg, calls, loads) for arg in args]
    if not kinds or not all(kinds):
        return None
    if name == "builtins.range" and len(kinds) <= 3 and "float" not in kinds:
        return "allocate"
    conversion = len(args) == 1 and name in _UNARY
    rounding = name == "builtins.round" and len(args) <= 2
    if (
        name.startswith("math.")
        or (name in {"builtins.min", "builtins.max"} and len(args) >= 2)
        or rounding
        or conversion
    ):
        return "pure"
    return None


def refine(calls, origins, loads):
    """Discharge protocol dispatch on proven builtin values."""
    result = dict(calls)
    for node, summary in calls.items():
        if summary.effect == "unknown" and (
            effect := _effect(node, summary.name, calls, origins, loads)
        ):
            result[node] = summary._replace(effect=effect, protocols=())
    return MappingProxyType(result)
