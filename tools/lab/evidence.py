"""Advisory result kinds and local effects for replayed Python expressions.

Effects exclude child evaluation and possible exceptions. A kind derived from
an annotation or a recognized call never proves that dispatch is pure.
"""

import ast

from pysayme import Config, vectorize
from pysayme.extract import import_map
from pysayme.origins import propagate
from pysayme.vecexpr import ARRAY, CASTS

from . import linker, partial, summaries

_UNKNOWN = ("dynamic", "unknown")
_ACCESS = {ast.Load: "read", ast.Store: "write", ast.Del: "delete"}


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
    for _, fn, scope in vectorize.scopes(tree, Config(), aliases):
        scopes[fn or tree] = scope
        hints.update(scope.scalar_hints())
        arrays = {p.arg: ARRAY for p in scope.params if scope.env.get(p.arg) == ARRAY}
        sources = propagate(
            scope,
            arrays,
            (ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Call),
        )
        for load, source in sources.items():
            if isinstance(source, ast.AST):
                if isinstance(source, ast.Call):
                    copies[load] = source
                hints[load] = _syntax(source)[0]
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
    kinds = {results[x][0] for x in operands}
    if not kinds.issubset(CASTS):
        return _UNKNOWN
    if isinstance(node.op, ast.Div):
        kinds.add("float")
    kind = "complex" if "complex" in kinds else "float" if "float" in kinds else "int"
    exact = all(isinstance(x, ast.Constant) for x in operands)
    return kind, "pure" if exact else "unknown"


def snapshot(files, studies=None):
    """Solve one project revision jointly, keyed by AST identity across modules."""
    scopes, copies, results, expressions = {}, {}, {}, {}
    for key, _, tree in files:
        hints, local, origins = _hints(tree)
        scopes.update(local)
        copies.update(origins)
        nodes = [node for node in ast.walk(tree) if isinstance(node, ast.expr)]
        expressions[key] = nodes
        for node in reversed(nodes):
            kind, effect = (
                _binary(node, results) if isinstance(node, ast.BinOp) else _syntax(node)
            )
            results[node] = hints.get(node, kind), effect
    edges, modeled, owners = linker.resolve(files, scopes)
    for call, (_, kind, effect, _) in modeled.items():
        results[call] = kind, effect
        results[call.func] = "callable", "read"
    summaries.refine(scopes, copies, results, _binary, edges, modeled)
    observed = summaries.observations(
        scopes, edges, {c: v[3] for c, v in modeled.items()}
    )
    outputs = {}
    for key, _, tree in files:
        nodes = expressions[key]
        links = {}
        for node in nodes:
            if node in edges:
                fn = edges[node]
                target = fn.op_id if owners[fn] == key else f"{owners[fn]}:{fn.op_id}"
                links[node.op_id] = (target, observed[node])
            elif node in modeled:
                name, _, _, tags = modeled[node]
                links[node.op_id] = (name, list(tags))
        if studies is not None:
            studies[key] = {
                loop.op_id: partial.analyze(scopes[owner], loop, results, links)
                for owner in ast.walk(tree)
                if owner in scopes
                for loop in scopes[owner].iterations()
            }
        outputs[key] = ({node.op_id: results[node] for node in nodes}, links)
    return outputs


def analyze(tree, links=None):
    """Return (value kind, local effect) by occurrence, including assignment targets."""
    results, targets = snapshot([("", "", tree)])[""]
    if links is not None:
        links.update(targets)
    return results
