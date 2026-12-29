"""Select induction-dependent arithmetic separately from array semantics."""

import ast

from pysayme.iteration import _builtin
from pysayme.vecexpr import ARRAYISH, _names


def _components(node):
    if isinstance(node, ast.Tuple):
        for part in node.elts:
            yield from _components(part)
    elif isinstance(node, ast.Slice):
        for bound in ast.iter_child_nodes(node):
            yield bound, True
    else:
        yield node, False


def _prefix(loop):
    """Only expressions with unconditional evaluation in the straight-line prefix."""
    for stmt in loop.body:
        conditional = isinstance(stmt, ast.If)
        if not conditional and not isinstance(
            stmt, (ast.Assign, ast.AugAssign, ast.Expr)
        ):
            break
        nodes = list(ast.walk(stmt.test if conditional else stmt))
        if any(
            isinstance(
                n, (ast.Lambda, ast.comprehension, ast.IfExp, ast.BoolOp, ast.NamedExpr)
            )
            or (isinstance(n, ast.Compare) and len(n.ops) > 1)
            for n in nodes
        ):
            break
        yield from nodes
        if conditional:
            break


def _parts(scope, loop):
    for node in _prefix(loop):
        if isinstance(node, ast.Subscript):
            yield from _components(node.slice)
        elif (
            isinstance(node, ast.Call)
            and not node.keywords
            and 1 <= len(node.args) <= 3
            and _builtin(node.func, scope) == "slice"
            and not (_names(node.func) & scope.module_bindings)
        ):
            for arg in node.args:
                yield arg, True


def _check_operands(scope, term, index, bound):
    for name in ast.walk(term):
        if isinstance(name, ast.Name) and name.id != index:
            hint = scope.scalar_hints().get(name)
            if hint in ("float", "bool") or scope.kind(name) in ARRAYISH:
                raise ValueError("non-integer index operand")
            if not bound and hint != "int":
                raise ValueError("unknown index operand")


def _induction(scope, loop, enumeration):
    form = scope.iterations()[loop]
    if (
        enumeration
        and form.kind == "enumerate"
        and isinstance(loop.target, ast.Tuple)
        and len(loop.target.elts) == 2
        and all(isinstance(node, ast.Name) for node in loop.target.elts)
    ):
        index, item = form.targets
        if index == item or _names(loop.iter.func) & scope.module_bindings:
            raise ValueError("ambiguous enumeration")
        return index
    if form.kind != "range" or not isinstance(loop.target, ast.Name):
        raise ValueError("not scalar range")
    func = loop.iter.func
    if not isinstance(func, ast.Name) or func.id in scope.module_bindings:
        raise ValueError("shadowed range")
    if isinstance(form.step, ast.Constant) and form.step.value == 0:
        raise ValueError("zero step")
    return loop.target.id


def terms(scope, loop, *, enumeration=True):
    """Retain entire arithmetic components, never selected children of a failed term."""
    index = _induction(scope, loop, enumeration)
    expressions = []
    for term, bound in _parts(scope, loop):
        if isinstance(term, ast.BinOp) and index in _names(term):
            _check_operands(scope, term, index, bound)
            expressions.append(term)
    if not expressions:
        raise ValueError("no index arithmetic in prefix")
    return expressions
