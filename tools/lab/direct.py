"""Structural evidence for direct iteration, independent of projection eligibility."""

import ast

from pysayme.iteration import _builtin
from pysayme.origins import propagate
from pysayme.passes import analysis
from pysayme.vecexpr import ARRAY, LISTED, REDUCE_OPS, _names

_LITERAL = {
    ast.List: "sequence",
    ast.ListComp: "sequence",
    ast.Tuple: "sequence",
    ast.Dict: "mapping",
    ast.DictComp: "mapping",
    ast.Set: "set",
    ast.SetComp: "set",
    ast.GeneratorExp: "iterator",
}
_BUILTINS = {
    **dict.fromkeys(
        ("list", "tuple", "str", "bytes", "bytearray", "range"), "sequence"
    ),
    **dict.fromkeys(("set", "frozenset"), "set"),
    "dict": "mapping",
}
_ANNOTATIONS = {
    **dict.fromkeys(("Sequence", "MutableSequence", "List", "Tuple"), "sequence"),
    **dict.fromkeys(("Mapping", "MutableMapping", "Dict"), "mapping"),
    **dict.fromkeys(("Set", "FrozenSet", "MutableSet"), "set"),
    "Iterator": "iterator",
    "Generator": "iterator",
}


def _annotation(scope, node):
    if isinstance(node, ast.Subscript):
        node = node.value
    if (
        not isinstance(node, (ast.Name, ast.Attribute))
        or _names(node) & scope.module_bindings
    ):
        return None
    module, _, name = (scope.res(node) or "").rpartition(".")
    if module in ("typing", "collections.abc"):
        return _ANNOTATIONS.get(name)
    return _BUILTINS.get(_builtin(node, scope))


@analysis
def _sources(scope):
    hints = {
        arg.arg: kind
        for arg in scope.params
        if (kind := _annotation(scope, arg.annotation))
    }
    return propagate(scope, hints, (*_LITERAL, ast.Constant, ast.Call))


def _source(scope, expr):
    origin = _sources(scope).get(expr, expr)
    if isinstance(origin, str):
        return origin
    if isinstance(origin, ast.Constant) and isinstance(origin.value, (str, bytes)):
        return "sequence"
    if isinstance(origin, ast.Call) and not _names(origin.func) & scope.module_bindings:
        name = _builtin(origin.func, scope)
        if name in ("iter", "map", "filter", "zip", "enumerate", "reversed"):
            return "iterator"
        if name in _BUILTINS:
            return _BUILTINS[name]
    return _LITERAL.get(type(origin)) or {ARRAY: "array", LISTED: "sequence"}.get(
        scope.kind(expr), "unknown"
    )


def reduction(stmt, carried):
    """Return a carried accumulator, operator and independent operand if present."""

    def update(name, op, value):
        if name in carried and type(op) in REDUCE_OPS and name not in _names(value):
            return name, type(op), value
        return None

    match stmt:
        case ast.AugAssign(target=ast.Name(id=name), op=op, value=value):
            return update(name, op, value)
        case ast.Assign(
            targets=[ast.Name(id=name)],
            value=ast.BinOp(left=ast.Name(id=left), op=op, right=value),
        ):
            return update(name, op, value) if name == left else None
    return None


def describe(scope, loop):
    """Classify the source and overlapping syntactic effects of a direct loop."""
    effects = scope.effects(loop)
    tags = {
        "carried": effects.carried,
        "reduction pattern": any(reduction(s, effects.carried) for s in loop.body),
        "control": effects.control,
        "memory write": effects.item_writes
        or effects.attribute_writes
        or effects.containers.shared_writes,
        "unresolved call": effects.containers.unresolved,
        "unsupported graph": effects.unsupported,
    }
    return {
        "source": _source(scope, loop.iter),
        "effects": sorted(k for k, present in tags.items() if present),
    }
