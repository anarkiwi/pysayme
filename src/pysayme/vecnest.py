"""Broadcast rewrite of loop nests: every loop variable becomes an axis.

Vectorizing the innermost loop adds an axis to the body; repeating that outward turns a
loop nest into one array expression over all its axes (the inside-out idea of
Liu, Liu and Wang, "Vectorizer", arXiv 2609.08088, specialised to this module's
provenance and without masks). Two shapes are rewritten:

MAP     ``for i..: for j..: out[i, j] = e``          ->  ``out[:n, :m] = e`` over (i, j)
REDUCE  ``for k..: acc = c; for n..: acc += e; out.append(acc)``  ->  a sum over axis n

The rewrite is a hint with a stated size: it builds one intermediate array with an
element per loop-nest iteration, so a nest whose product is large wants chunking.
"""

# pylint: disable=too-many-return-statements,too-many-branches

from __future__ import annotations

import ast
import math
from typing import NamedTuple

from .vecexpr import (
    ARRAY,
    Src,
    _EXTEND,
    _appended,
    _array,
    _assigned_name,
    _call,
    _np,
    _names,
    _offset,
    _Opaque,
    _counts,
    _shifted,
    _stop,
    _stores,
    _target,
    _text,
    _Vec,
    _end,
    _window,
)


class Axis(NamedTuple):
    """One loop of the nest: its variable, bounds, and the array it walks (if any)."""

    var: str
    lo: ast.AST
    stop: ast.AST
    array: ast.AST | None  # set for ``for v in A``; None for ``range``


def _axis(scope, loop):
    """The `Axis` of a ``for`` over a range or an ndarray, else None."""
    if loop.orelse or not isinstance(loop.target, ast.Name):
        return None
    it, var = loop.iter, loop.target.id
    if (
        isinstance(it, ast.Call)
        and scope.res(it.func) == "range"
        and 1 <= len(it.args) <= 2
    ):
        lo = it.args[0] if len(it.args) == 2 else ast.Constant(0)
        return Axis(var, lo, it.args[-1], None)
    if scope.kind(it) == ARRAY:
        return Axis(
            var, ast.Constant(0), ast.Call(ast.Name("len", ast.Load()), [it], []), it
        )
    return None


def _indices(node):
    """``(base, indices)`` of a subscript chain: ``a[i][j, k]`` is ``a, [i, j, k]``."""
    idx = []
    while isinstance(node, ast.Subscript):
        sl = node.slice
        idx = (list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]) + idx
        node = node.value
    return node, idx


def _slice(ax, known):
    """The slice of an output an axis walks."""
    stop = _stop(ax.stop, 0, known)
    if isinstance(ax.lo, ast.Constant) and ax.lo.value == 0:
        return ast.Slice() if ax.array is not None else ast.Slice(None, stop)
    return ast.Slice(ax.lo, stop)


class _VecN(_Vec):
    """`_Vec` over several axes: variables and subscripts become broadcastable arrays."""

    def __init__(self, scope, axes, written):
        super().__init__(scope, Src(None, {}), written)
        self.axes = axes
        self.index = {a.var: k for k, a in enumerate(axes)}
        self.used = set()  # axes the translation varies along
        self.same = None  # the store's indices, the one place `stored` may be read

    def place(self, node, used):
        """`node`, whose dimensions are the axes `used`, expanded to every axis."""
        n = len(self.axes)
        if list(used) == list(range(n)):
            return node
        elts = [ast.Slice() if k in used else ast.Constant(None) for k in range(n)]
        return ast.Subscript(node, ast.Tuple(elts, ast.Load()), ast.Load())

    def walk(self, e, depth):
        if isinstance(e, ast.Name) and e.id in self.index:
            k = self.index[e.id]
            ax = self.axes[k]
            self.dep = True
            self.used.add(k)
            if ax.array is not None:
                self.reads |= _names(ax.array)
                return self.place(_array(ax.array), [k])
            return self.place(_call("arange", ax.lo, ax.stop), [k])
        return super().walk(e, depth)

    def subscript(self, e):
        node, idx = _indices(e)
        if not isinstance(node, ast.Name) or node.id in self.written:
            raise _Opaque("subscript base")
        if self.scope.kind(node) != ARRAY:
            raise _Opaque("subscript of a non-array")
        if node.id == self.stored and [ast.dump(p) for p in idx] != self.same:
            raise _Opaque("reads an element another iteration stores")
        self.reads.add(node.id)
        out, used = [], []
        for part in idx:
            hit = self.axis_of(part)
            if hit is None:
                if _names(part) & (set(self.index) | self.written):
                    raise _Opaque("index")
                out.append(part)
                continue
            k, off = hit
            if used and k <= used[-1]:
                raise _Opaque("axes out of order")
            used.append(k)
            out.append(self.axis_window(node, len(out), self.axes[k], off))
        if not used:
            return e
        self.dep = True
        self.used.update(used)
        whole = ast.Subscript(
            node, out[0] if len(out) == 1 else ast.Tuple(out, ast.Load()), ast.Load()
        )
        if all(
            isinstance(p, ast.Slice) and p.lower is None and p.upper is None
            for p in out
        ):
            whole = node
        return self.place(whole, used)

    def axis_window(self, node, dim, ax, off):
        """The slice of dimension `dim` of array `node` that `ax`, shifted by `off`,
        reads. A start that is not a literal cannot be shown to stay at or above zero
        once shifted down, and a slice from below zero would count from the end."""
        lo = _shifted(ax.lo, off)
        if off < 0 and not isinstance(lo, ast.Constant):
            raise _Opaque("index may go below zero")
        base, hi = self.scope.bound(ax.stop)
        if base is None:
            return _window(lo, _stop(ax.stop, off, self.scope.counted))
        whole = dim == 0 and ast.dump(node) == ast.dump(base)
        return _window(lo, _end(base, off - hi, whole))

    def axis_of(self, part):
        """(axis number, offset) when `part` is an axis variable plus a literal."""
        for var, k in self.index.items():
            off = _offset(var, part)
            if off is not None:
                if self.axes[k].array is not None:
                    raise _Opaque("element variable used as an index")
                return k, off
        return None


def _store(stmt, names):
    """``(out, value)`` when `stmt` stores into ``out[v0, v1, ...]`` / ``out[v0][v1]``
    with exactly the loop variables `names`, in order, else None."""
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        node, idx = _indices(stmt.targets[0])
        if (
            isinstance(node, ast.Name)
            and [getattr(i, "id", None) for i in idx] == names
        ):
            return node.id, stmt.value
    return None


def _shape(axes):
    parts = []
    for ax in axes:
        parts.append(
            _text(ax.stop)
            if isinstance(ax.lo, ast.Constant) and ax.lo.value == 0
            else f"{_text(ax.stop)} - {_text(ax.lo)}"
        )
    return "(" + ", ".join(parts) + ("," if len(parts) == 1 else "") + ")"


def _sliced(out, axes, known):
    """``out[...]`` over the slices of `axes`, as text."""
    slices = [_slice(a, known) for a in axes]
    index = slices[0] if len(slices) == 1 else ast.Tuple(slices, ast.Load())
    return ast.unparse(ast.Subscript(ast.Name(out, ast.Load()), index, ast.Load()))


def rewrite(scope, node, done):
    """``(idiom, target, after)`` for a loop nest rooted at `node`, else None.

    Every ``for`` of the nest is added to `done`."""
    axes, loops, cur = [], [], node
    while True:
        ax = _axis(scope, cur)
        if ax is None:
            return None
        axes.append(ax)
        loops.append(cur)
        body = [s for s in cur.body if not isinstance(s, ast.Pass)]
        if len(body) == 1 and isinstance(body[0], ast.For):
            cur = body[0]
            continue
        break
    reduce = _reduction(scope, body, axes, loops)
    if len(axes) + (reduce is not None) < 2:
        return None
    lits = [
        a.stop.value
        for a in axes
        if isinstance(a.stop, ast.Constant) and isinstance(a.stop.value, int)
    ]
    if len(lits) == len(axes) and math.prod(lits) < scope.cfg.vectorize_min_trip:
        return None
    if reduce is not None:
        axes, loops, outer_vars, op, init, out, expr, acc = reduce
    else:
        got = _store(body[0], [a.var for a in axes]) if len(body) == 1 else None
        if got is None:
            return None
        outer_vars, op, init, acc = [a.var for a in axes], None, None, None
        out, expr = got
    written = _stores([s for loop in loops for s in loop.body])
    vec = _VecN(scope, axes, written)
    for a in axes:
        if (_names(a.lo) | _names(a.stop)) & (set(vec.index) | written):
            return None  # triangular or dependent bounds
        if not _counts(a.lo, scope.counted):
            return None  # a start below zero indexes from the end
    vec.stored = out
    if outer_vars is not None:
        if scope.kind(ast.Name(out, ast.Load())) != ARRAY:
            return None
        vec.same = [ast.dump(ast.Name(n, ast.Load())) for n in outer_vars]
    try:
        e = vec.go(expr)
    except _Opaque:
        return None
    # an axis the value does not vary along has length one, which a store broadcasts
    # but a sum along it or an ``extend`` of it does not repeat
    needed = set(range(len(axes))) if outer_vars is None else set()
    if op is not None:
        needed.add(len(axes) - 1)
    if not vec.dep or not needed <= vec.used:
        return None
    temps = [a.var for a in axes] + ([acc] if acc else [])
    if not all(scope.dead(node, n) for n in temps):
        return None
    if outer_vars is not None and not scope.apart(out, vec.reads):
        return None
    done.update(id(loop) for loop in loops)
    known = scope.counted
    note = f"  # builds an array of shape {_shape(axes)}"
    if op is None:
        return (
            "OUTER",
            _target(e),
            f"{_sliced(out, axes, known)} = {ast.unparse(e)}{note}",
        )
    name = "sum" if isinstance(op, ast.Add) else "prod"
    full = ast.unparse(
        ast.Call(_np(name), [e], [ast.keyword("axis", ast.Constant(-1))])
    )
    neutral = 0 if name == "sum" else 1
    if not (isinstance(init, ast.Constant) and init.value == neutral):
        full = f"{ast.unparse(init)} {'+' if name == 'sum' else '*'} {full}"
    if outer_vars is None:
        return "OUTER", name, f"{_EXTEND(out, full)}{note}"
    return "OUTER", name, f"{_sliced(out, axes[:-1], known)} = {full}{note}"


def _appends(stmt, acc):
    """The list `stmt` appends `acc` to (``<list>.append(acc)``), else None."""
    got = _appended(stmt)
    if got and isinstance(got[1], ast.Name) and got[1].id == acc:
        return got[0]
    return None


def _reduction(scope, body, axes, loops):
    """Match ``acc = c; for r..: acc += e; <store acc>`` at the bottom of the nest."""
    if len(body) != 3:
        return None
    init, inner, tail = body
    acc = _assigned_name(init)
    if acc is None:
        return None
    if not isinstance(init.value, ast.Constant) or not isinstance(inner, ast.For):
        return None
    red = _axis(scope, inner)
    ibody = [s for s in inner.body if not isinstance(s, ast.Pass)]
    if red is None or len(ibody) != 1 or not isinstance(ibody[0], ast.AugAssign):
        return None
    aug = ibody[0]
    if not (
        isinstance(aug.target, ast.Name)
        and aug.target.id == acc
        and isinstance(aug.op, (ast.Add, ast.Mult))
    ):
        return None
    outer_names = [a.var for a in axes]
    listed = _appends(tail, acc) if len(axes) == 1 else None
    if listed:
        return (
            axes + [red],
            loops + [inner],
            None,
            aug.op,
            init.value,
            listed,
            aug.value,
            acc,
        )
    got = _store(tail, outer_names)
    if got is None or not (isinstance(got[1], ast.Name) and got[1].id == acc):
        return None
    return (
        axes + [red],
        loops + [inner],
        outer_names,
        aug.op,
        init.value,
        got[0],
        aug.value,
        acc,
    )
