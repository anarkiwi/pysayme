"""Project a typed bitwise reduction as an ordered signed i64 fold."""

import ast
from itertools import pairwise

from pysayme.iteration import _builtin
from pysayme.vecexpr import _names
from pysayme.passes import analysis
from tools.affine_model import _integer as _bound
from .direct import reduction

_OPS = {ast.BitXor: "xori", ast.BitOr: "ori", ast.BitAnd: "andi"}


def _integer(scope, annotation):
    return (
        isinstance(annotation, ast.Name)
        and annotation.id not in scope.module_bindings
        and _builtin(annotation, scope) == "int"
    )


def _sequence(scope, source, params):
    if not isinstance(source, ast.Name) or not scope.single(source.id):
        return False
    annotation = params.get(source.id)
    if (
        not isinstance(annotation, ast.Subscript)
        or _names(annotation.value) & scope.module_bindings
    ):
        return False
    kind = _builtin(annotation.value, scope)
    element = annotation.slice
    if kind == "list":
        return _integer(scope, element)
    return (
        kind == "tuple"
        and isinstance(element, ast.Tuple)
        and len(element.elts) == 2
        and isinstance(element.elts[1], ast.Constant)
        and element.elts[1].value is Ellipsis
        and _integer(scope, element.elts[0])
    )


def _literal(node):
    try:
        _bound(node)
        return True
    except ValueError:
        return False


@analysis
def _seeds(scope):
    bodies = [scope.body]
    for node in scope.nodes():
        bodies.extend(
            values for _, values in ast.iter_fields(node) if isinstance(values, list)
        )
    seeds = {}
    for body in bodies:
        for stmt, following in pairwise(body):
            match stmt, following:
                case (
                    ast.Assign(targets=[ast.Name(id=name)], value=value),
                    ast.For(),
                ) if _literal(value):
                    seeds[following, name] = value.value
    return seeds


def _update(scope, loop):
    if len(loop.body) != 1 or loop.orelse:
        raise ValueError("multiple statements or control flow")
    if not isinstance(loop.target, ast.Name):
        raise ValueError("unpacked element")
    carried = scope.effects(loop).carried
    update = reduction(loop.body[0], carried)
    if not update:
        raise ValueError("no isolated reduction")
    acc, op, rhs = update
    if op not in _OPS:
        raise ValueError("non-bitwise update")
    if (
        carried != {acc}
        or acc in scope.shared
        or scope.binds[acc] != 2
        or loop.target.id == acc
        or loop.target.id in scope.shared
    ):
        raise ValueError("ambiguous accumulator")
    return acc, _OPS[op], rhs


def _word(scope, params, name, acc):
    """Restrict other bindings of the word to bitwise updates of integer inputs."""

    def integer(expr):
        if isinstance(expr, ast.Name):
            return expr.id in (name, acc) or (
                scope.single(expr.id) and _integer(scope, params.get(expr.id))
            )
        if isinstance(expr, ast.Constant):
            return isinstance(expr.value, int)
        return (
            isinstance(expr, ast.BinOp)
            and type(expr.op) in (*_OPS, ast.LShift, ast.RShift, ast.Sub)
            and integer(expr.left)
            and integer(expr.right)
        )

    writes = scope.values.get(name, [])
    return (
        _integer(scope, params.get(name))
        and name not in scope.shared
        and scope.binds[name] == 1 + len(writes)
        and all(map(integer, writes))
    )


def _term(scope, params, acc, item, rhs):
    if isinstance(rhs, ast.Name) and rhs.id == item:
        return "", [], "%element"
    if not (
        isinstance(rhs, ast.BinOp) and type(rhs.op) in _OPS and _literal(rhs.right)
    ):
        raise ValueError("unsupported element expression")
    arg, lines, value = "", [], "%element"
    match rhs.left:
        case ast.Name(id=x) if x == item:
            pass
        case ast.BinOp(
            left=ast.Name(id=word), op=ast.RShift(), right=ast.Name(id=x)
        ) if (x == item and word != item and _word(scope, params, word, acc)):
            arg = ", %word: i64"
            lines = [
                "%zero = arith.constant 0 : i64",
                "%last = arith.constant 63 : i64",
                "%valid = arith.cmpi sge, %element, %zero : i64",
                'cf.assert %valid, "negative shift count"',
                "%count = arith.minui %element, %last : i64",
                "%shifted = arith.shrsi %word, %count : i64",
            ]
            value = "%shifted"
        case _:
            raise ValueError("unsupported bit input")
    lines.extend(
        [
            f"%mask = arith.constant {rhs.right.value} : i64",
            f"%term = arith.{_OPS[type(rhs.op)]} {value}, %mask : i64",
        ]
    )
    return arg, lines, "%term"


def lower(scope, loop, name):
    """Return a typed fold or a reason to retain the loop as a diagnostic."""
    try:
        if scope.iterations()[loop].kind != "direct":
            raise ValueError("not direct iteration")
        if scope.effects(loop).unsupported:
            raise ValueError("unsupported graph")
        acc, op, rhs = _update(scope, loop)
        seed = _seeds(scope).get((loop, acc))
        if seed is None:
            raise ValueError("no adjacent integer seed")
        params = {a.arg: a.annotation for a in scope.params}
        if not _sequence(scope, loop.iter, params):
            raise ValueError("unknown integer element type")
        arg, lines, term = _term(scope, params, acc, loop.target.id, rhs)
        code = [
            f"func.func @{name}(%xs: memref<?xi64>{arg}) -> i64 {{",
            "  %lo = arith.constant 0 : index",
            "  %step = arith.constant 1 : index",
            "  %hi = memref.dim %xs, %lo : memref<?xi64>",
            f"  %seed = arith.constant {seed} : i64",
            "  %result = scf.for %i = %lo to %hi step %step iter_args(%acc = %seed) -> (i64) {",
            "    %element = memref.load %xs[%i] : memref<?xi64>",
            *("    " + line for line in lines),
            f"    %next = arith.{op} %acc, {term} : i64",
            "    scf.yield %next : i64",
            "  }",
            "  func.return %result : i64",
            "}",
        ]
        return "\n".join(code), ""
    except ValueError as error:
        return None, str(error)
