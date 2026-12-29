"""Project straight-line range loops onto one-dimensional memory accesses.

The model assumes builtin range and len, scalar arithmetic with no implicit
effects, and valid, non-overlapping elements of one stable buffer. It checks
index conflicts only. A symbolic trip count asks whether *any* extent admits
a conflict. Scalar recurrences and exceptions are outside the projection.
"""

import ast
from itertools import combinations_with_replacement
from math import gcd
from typing import NamedTuple

from pysayme.vecexpr import _stores


class Access(NamedTuple):
    """Read or write at scale * iteration + offset, in zero-based trip space."""

    write: bool
    scale: int
    offset: int

    def mlir(self, number):
        index = "%i" if self.scale == 1 else f"%i * {self.scale}"
        if not self.scale:
            index = str(self.offset)
        elif self.offset:
            index += f" + {self.offset}"
        op = "affine.store %v," if self.write else f"%r{number} = affine.load"
        return f"    {op} %buf[{index}] : memref<?xi32>"


def _conflict(left, right, trips):
    """Solve a*i - b*j = delta for distinct iterations inside the trip domain."""
    if not (left.write or right.write):
        return False
    a, b = left.scale, right.scale
    delta = right.offset - left.offset
    if not a or not b:
        if not (a or b):
            return not delta
        i, rem = divmod(delta if a else -delta, a or b)
        return not rem and i >= 0 and (trips is None or i < trips)
    divisor = gcd(a, b)
    if delta % divisor:
        return False
    a, b, delta = a // divisor, b // divisor, delta // divisor
    # All solutions are (i + b*t, j + a*t). Start at the first nonnegative pair.
    i = (delta * pow(a, -1, b)) % b
    j = (a * i - delta) // b
    t = max(0, -(j // a))
    i, j = i + b * t, j + a * t
    if i == j:
        i, j = i + b, j + a
    return i != j and (trips is None or max(i, j) < trips)


class Model(NamedTuple):
    """Memory projection with an optional constant trip count."""

    trips: int | None
    accesses: tuple[Access, ...]

    def native(self):
        if self.trips is not None and self.trips < 2:
            return "independent"
        pairs = combinations_with_replacement(self.accesses, 2)
        if any(_conflict(x, y, self.trips) for x, y in pairs):
            return "dependent"
        return "independent"

    def mlir(self, name):
        stop = "%n" if self.trips is None else str(self.trips)
        body = "\n".join(x.mlir(i) for i, x in enumerate(self.accesses))
        return (
            f"func.func @{name}(%n: index, %buf: memref<?xi32>, %v: i32) {{\n"
            f"  affine.for %i = 0 to {stop} {{\n{body}\n  }}\n  func.return\n}}"
        )


def _integer(node):
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        if 0 <= node.value < 1 << 63:
            return node.value
    raise ValueError("nonconstant or invalid bound")


def _domain(scope, desc):
    if desc.kind != "range" or not isinstance(desc.node.target, ast.Name):
        raise ValueError("not scalar range")
    func = desc.node.iter.func
    if not isinstance(func, ast.Name) or func.id in scope.module_bindings:
        raise ValueError("shadowed range")
    start = _integer(desc.start) if desc.start else 0
    step = _integer(desc.step) if desc.step else 1
    if not step:
        raise ValueError("zero step")
    stop = desc.stop
    match stop:
        case ast.Name() | ast.Attribute(value=ast.Name(), attr="size"):
            trips = None
        case ast.Call(func=ast.Name(id="len"), args=[ast.Name()], keywords=[]):
            if (
                "len" in scope.binds
                or "len" in scope.module_bindings
                or "len" in scope.al
            ):
                raise ValueError("shadowed len")
            trips = None
        case _:
            trips = max(0, (_integer(stop) - start + step - 1) // step)
    return start, step, trips


def _affine(node, induction):
    match node:
        case ast.Name(id=name) if name == induction:
            return 1, 0
        case ast.Constant(value=value) if isinstance(value, int) and not isinstance(
            value, bool
        ):
            return 0, value
        case ast.BinOp(left=left, op=op, right=right):
            a, x = _affine(left, induction)
            b, y = _affine(right, induction)
            if isinstance(op, ast.Add):
                return a + b, x + y
            if isinstance(op, ast.Sub):
                return a - b, x - y
            if isinstance(op, ast.Mult) and not (a and b):
                return a * y + b * x, x * y
    raise ValueError("non-affine index")


def index_coverage(loop):
    """Syntactic affine slices in range bodies, before checking memory semantics."""
    if not isinstance(loop, ast.For) or not isinstance(loop.target, ast.Name):
        return 0, 0
    matched = total = 0
    for stmt in loop.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Subscript):
                total += 1
                try:
                    _affine(node.slice, loop.target.id)
                except ValueError:
                    continue
                matched += 1
    return matched, total


def _reads(node):
    match node:
        case ast.Name() | ast.Constant():
            return
        case ast.Subscript():
            yield node
        case ast.UnaryOp(operand=value):
            yield from _reads(value)
        case ast.BinOp(left=left, right=right):
            yield from _reads(left)
            yield from _reads(right)
        case _:
            raise ValueError("unsupported expression")


def _accesses(loop):
    for stmt in loop.body:
        match stmt:
            case ast.Assign(targets=[target]) | ast.AugAssign(target=target):
                if isinstance(stmt, ast.AugAssign):
                    yield from ((node, False) for node in _reads(target))
                yield from ((node, False) for node in _reads(stmt.value))
                if isinstance(target, ast.Subscript):
                    yield target, True
                elif not isinstance(target, ast.Name):
                    raise ValueError("unsupported target")
            case _:
                raise ValueError("unsupported statement")


def extract(scope, loop):
    """Return (model, '') on success and (None, rejection reason) otherwise."""
    try:
        start, step, trips = _domain(scope, scope.iterations()[loop])
        variable = loop.target.id
        bases, accesses = set(), []
        for node, write in _accesses(loop):
            if not isinstance(node.value, ast.Name):
                raise ValueError("indirect base")
            bases.add(node.value.id)
            if len(bases) > 1:
                raise ValueError("unresolved alias")
            scale, offset = _affine(node.slice, variable)
            access = Access(write, scale * step, offset + scale * start)
            if not (0 <= access.scale < 1 << 63 and 0 <= access.offset < 1 << 63):
                raise ValueError("negative or oversized index")
            accesses.append(access)
        if not accesses:
            raise ValueError("no memory access")
        if variable in bases or _stores(loop.body) & (bases | {variable}):
            raise ValueError("rebound base or index")
        return Model(trips, tuple(accesses)), ""
    except ValueError as error:
        return None, str(error)
