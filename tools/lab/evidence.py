"""Advisory result kinds and local effects for replayed Python expressions.

Effects exclude child evaluation and possible exceptions. A kind derived from
an annotation or a recognized call never proves that dispatch is pure.
"""

import ast

from pysayme import Config, vectorize
from pysayme.extract import import_map
from pysayme.iteration import _builtin
from pysayme.origins import propagate
from pysayme.vecexpr import ARRAY, CASTS, FRESH

from . import summaries

_UNKNOWN = ("dynamic", "unknown")
_ACCESS = {ast.Load: "read", ast.Store: "write", ast.Del: "delete"}
_BUILTINS = {
    **{name: name for name in (*CASTS, "str", "bytes", "set")},
    "list": "sequence",
    "tuple": "sequence",
    "range": "sequence",
    "sorted": "sequence",
    "dict": "mapping",
    "len": "int",
}


def _call_kind(scope, func):
    if not isinstance(func, ast.Name | ast.Attribute):
        return None
    base = func if isinstance(func, ast.Name) else func.value
    if not isinstance(base, ast.Name) or base.id in scope.module_bindings:
        return None
    if base.id in scope.binds or base.id in scope.shared or "*" in scope.al:
        return None
    if base.id in scope.al:
        module, _, name = scope.res(func).rpartition(".")
        if module == "numpy" and name in FRESH | {"asarray"}:
            return ARRAY
    return _BUILTINS.get(_builtin(func, scope))


def _hints(tree):
    hints = {}
    aliases = {}
    top = set(tree.body)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            imported = import_map(node)
            for item in node.names:
                name = item.asname or item.name.partition(".")[0]
                target = imported.get(name, "") if node in top else ""
                aliases[name] = target if aliases.get(name, target) == target else ""
    scopes = {}
    copies = {}
    for qual, fn, scope in vectorize.scopes(tree, Config(), aliases):
        scopes[fn] = scope
        hints.update(scope.scalar_hints())
        arrays = {p.arg: ARRAY for p in scope.params if scope.env.get(p.arg) == ARRAY}
        sources = propagate(
            scope,
            arrays,
            (ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Call),
        )
        calls = {}
        if "." not in qual:
            for node in scope.nodes():
                if isinstance(node, ast.Call):
                    kind = _call_kind(scope, node.func)
                    if kind:
                        calls[node] = kind
            hints.update(calls)
        for load, source in sources.items():
            if isinstance(source, ast.AST):
                if isinstance(source, ast.Call):
                    copies[load] = source
                hints[load] = calls.get(source) or _syntax(source)[0]
            else:
                hints[load] = source
    return hints, scopes, copies


def _syntax(node):
    # pylint: disable=too-many-return-statements
    match node:
        case ast.Constant(value=value):
            return ("none" if value is None else type(value).__name__), "pure"
        case ast.Name():
            return "dynamic", _ACCESS[type(node.ctx)]
        case ast.List(ctx=ast.Load()) | ast.Tuple(ctx=ast.Load()):
            unpack = any(isinstance(e, ast.Starred) for e in node.elts)
            return "sequence", "unknown" if unpack else "allocate"
        case ast.Dict():
            return "mapping", (
                "allocate"
                if all(isinstance(k, ast.Constant) for k in node.keys)
                else "unknown"
            )
        case ast.Set():
            return "set", (
                "allocate"
                if all(isinstance(e, ast.Constant) for e in node.elts)
                else "unknown"
            )
        case ast.ListComp():
            return "sequence", "unknown"
        case ast.DictComp():
            return "mapping", "unknown"
        case ast.SetComp():
            return "set", "unknown"
        case ast.JoinedStr() | ast.FormattedValue():
            return "str", "unknown"
        case ast.UnaryOp(op=ast.Not()):
            return "bool", "unknown"
        case ast.Compare(ops=ops) if all(
            isinstance(op, ast.Is | ast.IsNot) for op in ops
        ):
            return "bool", "pure"
        case _:
            return _UNKNOWN


def _binary(node, results):
    if not isinstance(node.op, ast.Add | ast.Sub | ast.Mult | ast.Div):
        return _UNKNOWN
    operands = node.left, node.right
    kinds = {results[x.op_id][0] for x in operands}
    if not kinds.issubset(CASTS):
        return _UNKNOWN
    if isinstance(node.op, ast.Div):
        kinds.add("float")
    kind = "complex" if "complex" in kinds else "float" if "float" in kinds else "int"
    exact = all(isinstance(x, ast.Constant) for x in operands)
    return kind, "pure" if exact else "unknown"


def analyze(tree, links=None):
    """Return (value kind, local effect) by occurrence, including assignment targets."""
    hints, scopes, copies = _hints(tree)
    results = {}
    for node in reversed(list(ast.walk(tree))):
        if isinstance(node, ast.expr):
            kind, effect = (
                _binary(node, results) if isinstance(node, ast.BinOp) else _syntax(node)
            )
            results[node.op_id] = hints.get(node, kind), effect
    edges = summaries.refine(tree, scopes, copies, results, _binary)
    if links is not None:
        links.update(summaries.observations(scopes, edges))
    return results
