"""Conjunctive requirements for bounded extensions of lab projections."""

import ast
from dataclasses import replace
from functools import cached_property
from types import SimpleNamespace

from pysayme.origins import propagate
from pysayme.vecexpr import ARRAYISH, _names, _stores
from tools.affine_model import _accesses, _affine, _domain, _integer
from .indices import _parts
from .scalar import _assignments, _OPS


class _Probe:
    """Accumulate independent obstacles without accepting partial expressions."""

    def __init__(self, scope, loop):
        self.scope = scope
        self.loop = loop
        self.form = scope.iterations()[loop]
        self.written = _stores(loop.body)
        self.available = set()
        self.needs = set()
        self.barriers = set()

    @cached_property
    def literals(self):
        return propagate(self.scope, {}, (ast.Constant,))

    def _operand(self, node, mode):
        if isinstance(node, ast.Name):
            if node.id in self.available:
                return
            if node.id in self.written:
                self.barriers.add("carried scalar")
                return
            hint = self.scope.scalar_hints().get(node)
            if hint in ("float", "bool") or self.scope.kind(node) in ARRAYISH:
                self.barriers.add("non-integer operand")
                return
            if hint == "int" or mode == "bound":
                return
            if mode != "scalar" or node not in self.literals:
                self.needs.add("integer operand evidence")
                return
            node = self.literals[node]
        try:
            _integer(node)
        except ValueError:
            self.barriers.add("non-index literal")

    def _expression(self, node, mode):
        if isinstance(node, (ast.Constant, ast.Name)):
            self._operand(node, mode)
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.FloorDiv, ast.Mod)):
                self.needs.add(
                    "integer floor division"
                    if isinstance(node.op, ast.FloorDiv)
                    else "integer remainder"
                )
                if (
                    not isinstance(node.right, ast.Constant)
                    or not isinstance(node.right.value, int)
                    or node.right.value <= 0
                ):
                    self.barriers.add("unproved positive divisor")
            elif isinstance(node.op, (ast.BitOr, ast.BitAnd, ast.BitXor)):
                self.needs.add("integer bitwise operations")
            elif type(node.op) not in _OPS:
                self.barriers.add(f"unsupported operator {type(node.op).__name__}")
            self._expression(node.left, mode)
            self._expression(node.right, mode)
        else:
            self.barriers.add(f"unsupported expression {type(node).__name__}")

    def index(self, induction):
        terms = [
            (expr, bound)
            for expr, bound in _parts(self.scope, self.loop)
            if isinstance(expr, ast.BinOp) and induction in _names(expr)
        ]
        if not terms:
            self.barriers.add("no index arithmetic in prefix")
        for expr, bound in terms:
            self._expression(expr, "bound" if bound else "index")

    def scalar(self):
        for stmt in self.loop.body:
            single = SimpleNamespace(body=[stmt], target=self.loop.target)
            try:
                target, value = next(_assignments(single, self.written))
            except ValueError as error:
                self.barriers.add(f"{error} ({type(stmt).__name__})")
                continue
            self._expression(value, "scalar")
            if target is not None:
                self.available.add(target)

    def affine(self, induction, start, step):
        bases = set()
        for stmt in self.loop.body:
            try:
                for node, _ in _accesses(SimpleNamespace(body=[stmt])):
                    if not isinstance(node.value, ast.Name):
                        self.barriers.add("indirect base")
                    else:
                        bases.add(node.value.id)
                    try:
                        scale, offset = _affine(node.slice, induction)
                    except ValueError as error:
                        self.barriers.add(str(error))
                        continue
                    if not (
                        0 <= scale * step < 1 << 63
                        and 0 <= offset + scale * start < 1 << 63
                    ):
                        self.barriers.add("negative or oversized index")
            except ValueError as error:
                self.barriers.add(str(error))
        if len(bases) > 1:
            self.barriers.add("unresolved alias")
        if not bases:
            self.barriers.add("no direct memory access")
        if bases & (self.written | {induction}):
            self.barriers.add("rebound base or index")

    def domain(self):
        """Accept a computed stop only when each leaf is a supported bound."""

        def check(stop):
            if isinstance(stop, ast.BinOp) and type(stop.op) in _OPS:
                self.needs.add("symbolic range stop")
                check(stop.left)
                check(stop.right)
            else:
                _domain(self.scope, replace(self.form, stop=stop))

        try:
            check(self.form.stop)
            stop = (
                ast.Name(id="extent", ctx=ast.Load())
                if "symbolic range stop" in self.needs
                else self.form.stop
            )
            start, step, trips = _domain(self.scope, replace(self.form, stop=stop))
            if trips is not None and trips < 2:
                self.barriers.add("short range")
            return start, step
        except ValueError as error:
            self.barriers.add(str(error))
            return 0, 1

    def inspect(self, task):
        match self.form.kind, self.loop, task:
            case "range", ast.For(target=ast.Name(id=iv), iter=call), _:
                if (
                    not isinstance(call.func, ast.Name)
                    or call.func.id in self.scope.module_bindings
                ):
                    self.barriers.add("shadowed range")
                if (
                    isinstance(self.form.step, ast.Constant)
                    and self.form.step.value == 0
                ):
                    self.barriers.add("zero step")
            case (
                "enumerate",
                ast.For(
                    target=ast.Tuple(elts=[ast.Name(id=iv), ast.Name(id=item)]),
                    iter=call,
                ),
                "index",
            ):
                self.needs.add("enumerate induction")
                if iv == item or _names(call.func) & self.scope.module_bindings:
                    self.barriers.add("ambiguous enumeration")
                self.written.add(item)
            case _:
                self.barriers.add(f"unsupported iterator {self.form.kind}")
                return
        if iv in self.written:
            self.barriers.add("rebound induction")
        self.available.add(iv)
        if task == "index":
            self.index(iv)
        else:
            start, step = self.domain()
            if task == "scalar":
                self.scalar()
            else:
                self.affine(iv, start, step)


def analyze(scope, loop, task, reason):
    """Return required capabilities and hard exclusions for a projection."""
    if not reason:
        return set(), set()
    if task == "fold":
        return set(), {reason}
    probe = _Probe(scope, loop)
    if scope.effects(loop).unsupported:
        probe.barriers.add("unsupported or unreachable graph")
    probe.inspect(task)
    if not probe.needs and not probe.barriers:
        probe.barriers.add(reason)
    return probe.needs, probe.barriers
