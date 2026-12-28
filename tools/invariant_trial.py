"""Compare scalar dependency propagation with xDSL LICM on committed sources."""

import ast
from collections import Counter
import json
import resource
from time import perf_counter

from numerical_baseline import resolve, snapshot_parser, sources
from pysayme import Config, vectorize
from pysayme.vecexpr import _assigned_name

NESTED = (ast.Lambda, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)

OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}


def native(operations):
    """Propagate dependence in definition order over the AST's scalar expressions."""
    invariant = set()
    for i, (_, left, right) in enumerate(operations):
        if all(
            x in invariant if isinstance(x, int) else x != "varying"
            for x in (left, right)
        ):
            invariant.add(i)
    return invariant


def _literal(node):
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    )


def _builtin(node, names):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in names
    )


def _slice(loop, env, lookup):
    """Extract integer arithmetic and its source locations from straight-line code."""
    values = {**env, loop.target.id: "varying"}
    operations, nodes = [], []

    def visit(expr):
        if isinstance(expr, ast.Name):
            value = values.get(expr.id)
            if (
                lookup is not None
                and isinstance(expr.ctx, ast.Load)
                and expr.id not in values
            ):
                value = lookup(expr)
            return value
        if _literal(expr):
            return f"#{expr.value}"
        if not isinstance(expr, ast.BinOp) or type(expr.op) not in OPS:
            if not isinstance(expr, NESTED):
                for child in ast.iter_child_nodes(expr):
                    visit(child)
            return None
        left, right = visit(expr.left), visit(expr.right)
        if left is None or right is None:
            return None
        if all(isinstance(x, str) and x.startswith("#") for x in (left, right)):
            return "#constant"
        operations.append((OPS[type(expr.op)], left, right))
        nodes.append(expr)
        return len(nodes) - 1

    for stmt in loop.body:
        if not isinstance(stmt, (ast.Assign, ast.AugAssign, ast.Expr, ast.AnnAssign)):
            break
        if any(isinstance(n, ast.NamedExpr) for n in ast.walk(stmt)):
            break
        name = _assigned_name(stmt)
        if name is not None:
            values[name] = visit(stmt.value)
        else:
            visit(stmt)
            for n in ast.walk(stmt):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    values.pop(n.id, None)
    return operations, nodes


def _reason(loop, available):
    if not isinstance(loop, ast.For) or not isinstance(loop.target, ast.Name):
        return "loop form"
    it = loop.iter
    if (
        "range" not in available
        or not _builtin(it, {"range"})
        or it.keywords
        or not 1 <= len(it.args) <= 3
    ):
        return "iterator"
    try:
        args = [ast.literal_eval(arg) for arg in it.args]
    except (ValueError, TypeError):
        return None
    if not all(isinstance(arg, int) for arg in args):
        return "iterator"
    if len(args) == 3 and not args[2]:
        return "invalid step"
    return None if range(*args)[1:] else "short range"


def _bindings(tree):
    hidden = set()
    reserved = {"range", "len", "int"}
    for item in ast.walk(tree):
        if isinstance(item, ast.Name) and not isinstance(item.ctx, ast.Load):
            reserved.discard(item.id)
        elif isinstance(item, ast.arg):
            reserved.discard(item.arg)
        elif isinstance(item, ast.alias):
            if item.name == "*":
                reserved.clear()
            hidden.add(item.asname or item.name.split(".")[0])
        elif isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            hidden.add(item.name)
        elif isinstance(item, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            hidden.add(item.name)
        elif isinstance(item, ast.MatchMapping):
            hidden.add(item.rest)
    return reserved - hidden, hidden


def trials(tree, query=None):
    """Yield each considered loop, its exclusion reason or its dependency slice."""
    available, hidden = _bindings(tree)
    for _, fn, scope in vectorize.scopes(tree, Config()):
        if fn is None:
            continue
        env = {}
        for name, values in scope.values.items():
            if (
                values
                and name not in hidden
                and scope.once(name)
                and (_literal(values[0]) or _builtin(values[0], available - {"range"}))
            ):
                env[name] = "$" + name

        def lookup(expr, current=scope):
            if expr.id not in hidden and current.once(expr.id) and query(expr) == "int":
                return "$" + expr.id
            return None

        for loop in scope.nodes():
            if isinstance(loop, (ast.For, ast.While)):
                reason = _reason(loop, available)
                ops, nodes = (
                    ([], []) if reason else _slice(loop, env, lookup if query else None)
                )
                yield loop, reason or (
                    "eligible" if ops else "no scalar slice"
                ), ops, nodes


def measure(repo, package, revision, backend):
    commit = resolve(repo, revision)
    detect = native
    start = perf_counter()
    if backend == "xdsl":
        from invariant_xdsl import detect  # pylint: disable=import-outside-toplevel
    imported = perf_counter()
    counts, hits = Counter(), []
    elapsed = 0.0
    for path, source in sources(repo, package, commit):
        tree = ast.parse(source, path)
        counts["loops"] += sum(
            isinstance(n, (ast.For, ast.While)) for n in ast.walk(tree)
        )
        for loop, reason, ops, nodes in trials(tree):
            counts["considered"] += 1
            counts[reason] += 1
            if not ops:
                continue
            counts["operations"] += len(ops)
            before = perf_counter()
            indices = detect(ops)
            elapsed += perf_counter() - before
            for i in sorted(indices):
                node = nodes[i]
                hits.append(
                    (path, loop.lineno, node.lineno, node.col_offset, ast.unparse(node))
                )
    return {
        "backend": backend,
        "commit": commit,
        "counts": counts,
        "hits": hits,
        "import_s": imported - start,
        "scan_s": perf_counter() - imported,
        "detect_s": elapsed,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def main():
    parser = snapshot_parser(__doc__)
    parser.add_argument("--backend", choices=("native", "xdsl"), default="native")
    print(json.dumps(measure(**vars(parser.parse_args())), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
